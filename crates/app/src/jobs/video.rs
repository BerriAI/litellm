//! Video jobs (design §8.18.3 D): creation, remix, edit and extension priced by the seconds of
//! the clip, the provider calls of a video job, and the reads of a finished clip.
//!
//! A remix, an edit or an extension names a video the caller owns. The gateway reads that video
//! from its own rows, runs the new job on the deployment that holds it, and sends the provider
//! its own id of the clip, never the id the client wrote. How a failed job is billed is declared
//! by the deployment and never guessed.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use futures_util::{StreamExt, TryStreamExt};
use http::HeaderMap;
use litellm_domain::billing::SettlementBasis;
use litellm_domain::cost::meter::{Meter, OutputUnit};
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::jobs::billing::{failed_basis, video_resolution, video_seconds};
use litellm_domain::jobs::{JobKind, JobTerminal};
use litellm_domain::money::Quantity;
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::state::async_job::AsyncJobState;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource, VideoResolution};
use litellm_ports::async_jobs::AsyncJobRow;
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::media::StagedFile;
use litellm_ports::provider::{
    Call, CancelAck, JobPoll, ProviderId, ProviderJobRef, ProviderRegistry, ProviderResourceRef,
    UpstreamError, VideoRequest, upstream_model_of,
};
use litellm_ports::upload::{BodyStream, TEXT_FIELDS_BYTES, TextFields, UploadParser};
use litellm_protocol::{Extra, Nullable, video};
use rust_decimal::prelude::ToPrimitive;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::async_jobs::{
    AsyncJobService, Finalized, JobAdmission, JobCreate, JobEndpoint, JobTarget,
    authorize_deployment, current_price_version, resolve_group, sanitize_status, service_bound,
};
use crate::auth::Principal;
use crate::catalog::lookup;
use crate::config::{Snapshot, SnapshotHandle};
use crate::error::{AppError, bounded_count};
use crate::inference::audio::container_duration;
use crate::inference::media::read_whole;
use crate::resources::ManagedResourceService;
use crate::resources::files::{base_url, gateway_fault, view_of};
use crate::router::group_deployments;
use crate::uploads::{BodyLimits, FileCheck, FileKind, UploadRoute};

const LIST_MAX: u32 = 100;
const COMPLETED: &str = "completed";
const CHARACTER: &str = "character";
const NOT_FOUND: u16 = 404;
const MAX_NAME_CHARS: usize = 256;

const CREATE_TEXT: &[&str] = &["model", "prompt", "seconds", "size"];
const CREATE_FILE: &str = "input_reference";
const CHARACTER_TEXT: &[&str] = &["model", "name"];
const CHARACTER_FILE: &str = "video";

/// The provider calls of video jobs.
pub struct VideoEndpoint {
    providers: Arc<ProviderRegistry>,
    timeouts: Timeouts,
    budget: Duration,
}

impl VideoEndpoint {
    pub fn new(
        providers: Arc<ProviderRegistry>,
        timeouts: Timeouts,
        budget: Duration,
    ) -> VideoEndpoint {
        VideoEndpoint {
            providers,
            timeouts,
            budget,
        }
    }

    fn port(&self, row: &DeploymentRow) -> Option<Arc<dyn litellm_ports::provider::VideoProvider>> {
        self.providers
            .get(&ProviderId(row.provider.clone()))
            .and_then(|ports| ports.families.video.clone())
    }

    fn refuse<T>() -> Result<T, UpstreamError> {
        Err(gateway_fault(UpstreamErrorClass::BadRequest))
    }
}

fn clip(seconds: u64, resolution: &str) -> Usage {
    Usage {
        service: BTreeMap::from([(
            ServiceUnit::VideoOutSeconds {
                resolution: VideoResolution::new(resolution),
            },
            Quantity::from_u64(seconds),
        )]),
        usage_source: UsageSource::Upstream,
        ..Usage::estimated()
    }
}

fn reported_seconds(usage: &Usage) -> bool {
    usage.service.iter().any(|(unit, quantity)| {
        matches!(unit, ServiceUnit::VideoOutSeconds { .. })
            && quantity.value() > rust_decimal::Decimal::ZERO
    })
}

/// What a failed job is charged: the seconds and resolution the creation recorded.
fn creation_usage(metadata: &Value) -> Option<Usage> {
    let seconds = metadata.get("seconds")?.as_u64()?;
    let resolution = metadata.get("resolution")?.as_str()?;
    Some(clip(seconds, resolution))
}

/// The unit a clip of `resolution` is metered in.
fn out_seconds(resolution: &str) -> ServiceUnit {
    ServiceUnit::VideoOutSeconds {
        resolution: VideoResolution::new(resolution),
    }
}

fn is_character(metadata: &Value) -> bool {
    metadata.get("operation").and_then(Value::as_str) == Some(CHARACTER)
}

/// What a character is charged: the seconds of the clip it was made from, which the creation
/// recorded from the clip's own header.
fn character_usage(metadata: &Value) -> Option<Usage> {
    let seconds = metadata.get("seconds")?.as_u64()?;
    Some(Usage {
        service: BTreeMap::from([(ServiceUnit::VideoInSeconds, Quantity::from_u64(seconds))]),
        usage_source: UsageSource::Upstream,
        ..Usage::estimated()
    })
}

/// A character as the job poller sees it: the clip is complete the moment the upstream has it.
fn finished(character: video::Character) -> video::Video {
    video::Video {
        id: character.id,
        status: COMPLETED.to_owned(),
        object: character.object,
        model: None,
        size: None,
        seconds: None,
        progress: None,
        completed_at: Nullable::Absent,
        extra: character.extra,
    }
}

impl JobEndpoint for VideoEndpoint {
    type Create = VideoRequest;
    type Status = video::Video;
    const KIND: JobKind = JobKind::Video;
    const PREFIX: &'static str = "video";

    fn submit<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        req: &'a VideoRequest,
    ) -> BoxFuture<'a, Result<ProviderJobRef, UpstreamError>> {
        Box::pin(async move {
            let Some(port) = self.port(target.deployment) else {
                return Self::refuse();
            };
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            let span =
                tracing::info_span!("provider.video.create", deployment = %target.deployment.id);
            port.submit(Call {
                request: req.clone(),
                deployment: &view,
                credentials: target.credentials,
                timeouts: self.timeouts,
                request_budget: Instant::now() + self.budget,
                cancel: CancellationToken::new(),
                span: &span,
                attempt_index: 0,
                session_id: None,
                client_headers: litellm_ports::provider::ClientHeaders::default(),
            })
            .await
        })
    }

    fn poll<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<JobPoll<video::Video>, UpstreamError>> {
        Box::pin(async move {
            let Some(port) = self.port(target.deployment) else {
                return Self::refuse();
            };
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            if is_character(target.metadata) {
                return match port.character_on(&view, target.credentials, job).await {
                    Ok(character) => Ok(JobPoll::Terminal(
                        finished(character),
                        JobTerminal::Completed,
                    )),
                    Err(error) if error.status == Some(NOT_FOUND) => Ok(JobPoll::NotFound),
                    Err(error) => Err(error),
                };
            }
            port.poll(&view, target.credentials, job).await
        })
    }

    fn cancel<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<CancelAck, UpstreamError>> {
        Box::pin(async move {
            let Some(port) = self.port(target.deployment) else {
                return Self::refuse();
            };
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            port.cancel(&view, target.credentials, job).await
        })
    }

    fn finalize<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        job: &'a ProviderJobRef,
        status: &'a video::Video,
        terminal: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>> {
        Box::pin(async move {
            let unprovable = |why: &'static str| {
                tracing::warn!(event = "video_usage_unprovable", why,
                    deployment = %target.deployment.id, ?terminal);
                gateway_fault(UpstreamErrorClass::Server)
            };
            let (usage, basis) = match terminal {
                JobTerminal::Completed if is_character(target.metadata) => (
                    character_usage(target.metadata)
                        .ok_or_else(|| unprovable("character creation facts missing"))?,
                    SettlementBasis::Authoritative,
                ),
                JobTerminal::Completed => {
                    let Some(port) = self.port(target.deployment) else {
                        return Self::refuse();
                    };
                    let base = base_url(target.deployment)?;
                    let view = view_of(target.deployment, &base);
                    let usage = port
                        .finalize(&view, target.credentials, job, status)
                        .await?;
                    if !reported_seconds(&usage) {
                        return Err(unprovable("completed without seconds"));
                    }
                    (usage, SettlementBasis::Authoritative)
                }
                JobTerminal::Failed => {
                    let basis = failed_basis(target.deployment.params.failed_job_billing)
                        .map_err(|_| unprovable("failed_job_billing not declared"))?;
                    match basis {
                        SettlementBasis::ProvenZero => (Usage::default(), basis),
                        _ => (
                            creation_usage(target.metadata)
                                .ok_or_else(|| unprovable("creation facts missing"))?,
                            basis,
                        ),
                    }
                }
                JobTerminal::Cancelled | JobTerminal::Expired => {
                    return Err(unprovable("ended without a provable outcome"));
                }
            };
            Ok(Finalized {
                usage,
                basis,
                evidence: None,
                derived: Vec::new(),
                charge: None,
            })
        })
    }

    fn label(status: &video::Video) -> String {
        status.status.clone()
    }
}

/// Settings of the video service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoConfig {
    /// The longest clip, and the length a request that names none is bounded by.
    pub max_seconds: u32,
}

impl Default for VideoConfig {
    fn default() -> VideoConfig {
        VideoConfig { max_seconds: 20 }
    }
}

/// What a new video job is, before its money is reserved.
struct NewJob {
    group: ModelGroupId,
    deployment: DeploymentRow,
    request: VideoRequest,
    model: String,
    upstream_model: String,
    /// The unit the job is metered in, and how many of it.
    unit: ServiceUnit,
    seconds: u64,
    /// The tier of the clip; a character has none.
    resolution: Option<String>,
    size: Option<String>,
    operation: &'static str,
    source: Option<String>,
    /// The name of a character.
    name: Option<String>,
}

/// A video the caller owns, as a new job builds on it.
struct Source {
    id: String,
    group: ModelGroupId,
    deployment: DeploymentRow,
    provider_id: ProviderResourceRef,
    model: String,
    seconds: u64,
    resolution: String,
}

pub struct VideoService {
    jobs: Arc<AsyncJobService>,
    endpoint: Arc<VideoEndpoint>,
    resources: Arc<ManagedResourceService>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
    parser: Arc<dyn UploadParser>,
    limits: BodyLimits,
    cfg: VideoConfig,
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

/// The value of a form field that appears once; a repeated name is refused, since the first and
/// the last of two equal names would be two different requests.
fn once(fields: &TextFields, name: &str) -> Result<Option<String>, AppError> {
    let mut all = fields.all(name);
    let first = all.next().map(str::to_owned);
    if all.next().is_some() {
        return Err(invalid("a field is repeated"));
    }
    Ok(first)
}

/// A character request as the multipart body carries it.
pub struct CharacterUpload {
    model: String,
    name: String,
    clip: StagedFile,
}

impl VideoService {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        jobs: Arc<AsyncJobService>,
        endpoint: Arc<VideoEndpoint>,
        resources: Arc<ManagedResourceService>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
        parser: Arc<dyn UploadParser>,
        limits: BodyLimits,
        cfg: VideoConfig,
    ) -> VideoService {
        VideoService {
            jobs,
            endpoint,
            resources,
            snapshot,
            clock,
            parser,
            limits,
            cfg,
        }
    }

    /// The text fields of a multipart body and its one file, read whole under the route's limits
    /// and judged by its name, declared type and first bytes. A field or a file part the call
    /// does not take is refused, and so is a second file.
    async fn staged(
        &self,
        headers: &HeaderMap,
        body: BodyStream,
        text: &[&str],
        file: &str,
    ) -> Result<(TextFields, Option<(StagedFile, FileKind)>), AppError> {
        let cap = self.limits.resolve(UploadRoute::Videos, None);
        let limits = self.limits.upload_limits(UploadRoute::Videos, None);
        let mut source = self.parser.parse(headers, body, limits).await?;
        let fields = source.next_text_fields(TEXT_FIELDS_BYTES).await?;
        if fields.0.iter().any(|f| !text.contains(&f.name.as_str())) {
            return Err(invalid("the form has a field this call does not take"));
        }
        let mut staged = None;
        while let Some(part) = source.next_file_part().await? {
            if part.name != file || staged.is_some() {
                return Err(invalid("the upload has a file this call does not take"));
            }
            let check = FileCheck::of(
                UploadRoute::Videos,
                part.filename.as_deref(),
                part.content_type.as_deref(),
            )?;
            let mut total = 0_u64;
            let received = read_whole(
                part,
                check,
                cap.file_bytes,
                &mut total,
                cap.total_file_bytes,
            )
            .await?;
            let kind = received.check.kind();
            staged = Some((
                StagedFile {
                    field: received.name,
                    filename: Some(received.check.filename.as_str().to_owned()),
                    duration_seconds: container_duration(
                        received.check.extension(),
                        &received.data,
                    ),
                    content_type: Some(received.check.content_type),
                    data: received.data,
                    dimensions: None,
                },
                kind,
            ));
        }
        Ok((fields, staged))
    }

    /// The create request of a multipart body, with the `input_reference` file it carries.
    pub async fn form(
        &self,
        headers: &HeaderMap,
        body: BodyStream,
    ) -> Result<(video::CreateRequest, Option<StagedFile>), AppError> {
        let (fields, reference) = self.staged(headers, body, CREATE_TEXT, CREATE_FILE).await?;
        let request = video::CreateRequest {
            prompt: once(&fields, "prompt")?.ok_or_else(|| invalid("prompt is required"))?,
            model: once(&fields, "model")?,
            seconds: once(&fields, "seconds")?,
            size: once(&fields, "size")?,
            extra: Extra::new(),
        };
        Ok((request, reference.map(|(file, _)| file)))
    }

    /// The character request of a multipart body: the model that serves it, the name, and the
    /// clip the character is made from, which must be a video.
    pub async fn character_form(
        &self,
        headers: &HeaderMap,
        body: BodyStream,
    ) -> Result<CharacterUpload, AppError> {
        let (fields, clip) = self
            .staged(headers, body, CHARACTER_TEXT, CHARACTER_FILE)
            .await?;
        let (clip, kind) = clip.ok_or_else(|| invalid("a video file is required"))?;
        if kind != FileKind::Video {
            return Err(invalid("the file of a character must be a video"));
        }
        Ok(CharacterUpload {
            model: once(&fields, "model")?
                .filter(|m| !m.is_empty())
                .ok_or_else(|| invalid("model is required"))?,
            name: once(&fields, "name")?.ok_or_else(|| invalid("name is required"))?,
            clip,
        })
    }

    fn declared(&self, deployment: &DeploymentRow) -> Result<(), AppError> {
        if deployment.params.failed_job_billing.is_none() {
            tracing::error!(event = "video_deployment_config", deployment = %deployment.id,
                "the deployment does not declare failed_job_billing");
            return Err(AppError::Internal(
                "the video deployment does not declare how failed jobs are billed",
            ));
        }
        Ok(())
    }

    /// The label of the dearest resolution the entry prices, for a request that names no size.
    fn dearest(snapshot: &Snapshot, deployment: &DeploymentRow, model: &str) -> String {
        snapshot
            .catalog_for(deployment.owner_org)
            .and_then(|catalog| lookup(catalog, &deployment.provider, model))
            .and_then(|entry| {
                entry
                    .lowered
                    .prices
                    .online_base_rates()
                    .filter_map(|(meter, rate)| match meter {
                        Meter::Output(OutputUnit::VideoSecond(res)) => Some((res, rate)),
                        _ => None,
                    })
                    .max_by_key(|(_, rate)| *rate)
                    .map(|(res, _)| res.as_ref().map(|r| r.as_str().to_owned()))
            })
            .flatten()
            .unwrap_or_else(|| "auto".to_owned())
    }

    /// The deployment of the model group `model` names that serves video jobs, and the model
    /// name the upstream knows it by.
    fn serving(
        &self,
        snapshot: &Snapshot,
        principal: &Principal,
        model: &str,
    ) -> Result<(ModelGroupId, DeploymentRow, String), AppError> {
        let (group, captured) = resolve_group(snapshot, principal, model)?;
        let candidates = group_deployments(snapshot, principal, group);
        if candidates.is_empty() {
            return Err(AppError::ModelNotFound);
        }
        let deployment = candidates
            .into_iter()
            .find(|d| self.endpoint.port(d).is_some())
            .ok_or(AppError::ModelNotFound)?;
        self.declared(&deployment)?;
        let upstream_model = upstream_model_of(&deployment, captured.as_deref()).into_owned();
        Ok((group, deployment, upstream_model))
    }

    /// Creates a new clip (`POST /v1/videos`), from the `input_reference` file when there is one.
    pub async fn create(
        &self,
        principal: &Principal,
        request_id: RequestId,
        req: video::CreateRequest,
        reference: Option<StagedFile>,
    ) -> Result<video::Video, AppError> {
        if !req.extra.is_empty() {
            return Err(invalid("the request has a field a video does not take"));
        }
        let model = req
            .model
            .clone()
            .filter(|m| !m.is_empty())
            .ok_or_else(|| invalid("model is required"))?;
        let seconds = match &req.seconds {
            Some(text) => video_seconds(text, self.cfg.max_seconds)
                .ok_or_else(|| invalid("seconds is out of range"))?,
            None => self.cfg.max_seconds,
        };
        if let Some(size) = &req.size
            && video_resolution(size).is_none()
        {
            return Err(invalid("size must be <width>x<height>"));
        }
        let snapshot = self.snapshot.load();
        let (group, deployment, upstream_model) = self.serving(&snapshot, principal, &model)?;
        let resolution = match &req.size {
            Some(size) => video_resolution(size).unwrap_or_default(),
            None => Self::dearest(&snapshot, &deployment, &upstream_model),
        };
        let size = req.size.clone();
        let mut provider = req;
        provider.model = Some(upstream_model.clone());
        let request = match reference {
            Some(reference) => VideoRequest::CreateFromReference {
                request: provider,
                reference,
            },
            None => VideoRequest::Create(provider),
        };
        let row = self
            .dispatch(
                principal,
                request_id,
                NewJob {
                    group,
                    deployment,
                    request,
                    model,
                    upstream_model,
                    unit: out_seconds(&resolution),
                    seconds: u64::from(seconds),
                    resolution: Some(resolution),
                    size,
                    operation: "create",
                    source: None,
                    name: None,
                },
            )
            .await?;
        self.view(principal, &row, None).await
    }

    /// Remixes a finished clip (`POST /v1/videos/{id}/remix`).
    pub async fn remix(
        &self,
        principal: &Principal,
        request_id: RequestId,
        source: &str,
        req: video::RemixRequest,
    ) -> Result<video::Video, AppError> {
        if !req.extra.is_empty() {
            return Err(invalid("the request has a field a remix does not take"));
        }
        let base = self.source(principal, source).await?;
        let request = VideoRequest::Remix {
            source: base.provider_id.clone(),
            request: req,
        };
        let seconds = base.seconds;
        self.derived(principal, request_id, base, request, seconds, "remix")
            .await
    }

    /// Edits a finished clip (`POST /v1/videos/edits`).
    pub async fn edit(
        &self,
        principal: &Principal,
        request_id: RequestId,
        req: video::EditRequest,
    ) -> Result<video::Video, AppError> {
        if !req.extra.is_empty() || !req.video.extra.is_empty() {
            return Err(invalid("the request has a field an edit does not take"));
        }
        let base = self.source(principal, &req.video.id).await?;
        let request = VideoRequest::Edit {
            source: base.provider_id.clone(),
            request: req,
        };
        let seconds = base.seconds;
        self.derived(principal, request_id, base, request, seconds, "edit")
            .await
    }

    /// Extends a finished clip (`POST /v1/videos/extensions`).
    pub async fn extend(
        &self,
        principal: &Principal,
        request_id: RequestId,
        req: video::ExtensionRequest,
    ) -> Result<video::Video, AppError> {
        if !req.extra.is_empty() || !req.video.extra.is_empty() {
            return Err(invalid(
                "the request has a field an extension does not take",
            ));
        }
        let added = match &req.seconds {
            Some(text) => video_seconds(text, self.cfg.max_seconds)
                .ok_or_else(|| invalid("seconds is out of range"))?,
            None => self.cfg.max_seconds,
        };
        let base = self.source(principal, &req.video.id).await?;
        let request = VideoRequest::Extend {
            source: base.provider_id.clone(),
            request: req,
        };
        let seconds = base.seconds.saturating_add(u64::from(added));
        self.derived(principal, request_id, base, request, seconds, "extension")
            .await
    }

    async fn derived(
        &self,
        principal: &Principal,
        request_id: RequestId,
        base: Source,
        request: VideoRequest,
        seconds: u64,
        operation: &'static str,
    ) -> Result<video::Video, AppError> {
        let upstream_model = upstream_model_of(&base.deployment, None).into_owned();
        self.declared(&base.deployment)?;
        let row = self
            .dispatch(
                principal,
                request_id,
                NewJob {
                    group: base.group,
                    deployment: base.deployment,
                    request,
                    model: base.model,
                    upstream_model,
                    unit: out_seconds(&base.resolution),
                    seconds,
                    resolution: Some(base.resolution),
                    size: None,
                    operation,
                    source: Some(base.id),
                    name: None,
                },
            )
            .await?;
        self.view(principal, &row, None).await
    }

    /// The finished clip `raw` names when the caller owns it, with the deployment that holds it.
    /// Every refusal, whoever the owner is, is one `NotFound`.
    async fn source(&self, principal: &Principal, raw: &str) -> Result<Source, AppError> {
        let (row, open) = self.jobs.opened(JobKind::Video, raw, principal).await?;
        if is_character(&open.metadata) {
            return Err(AppError::NotFound);
        }
        if row.state != AsyncJobState::Finished {
            return Err(AppError::ResourceNotReady);
        }
        if row.provider_status.as_deref() != Some(COMPLETED) {
            return Err(invalid("the video did not complete"));
        }
        let resource = self.resources.get(raw, principal).await?;
        let group = resource
            .placement
            .first()
            .copied()
            .ok_or(AppError::NotFound)?;
        authorize_deployment(&self.snapshot.load(), principal, group, open.deployment.id)?;
        let facts = &open.metadata;
        let model = facts
            .get("model")
            .and_then(Value::as_str)
            .ok_or(AppError::Internal("a video job has no recorded model"))?
            .to_owned();
        let seconds = facts
            .get("seconds")
            .and_then(Value::as_u64)
            .ok_or(AppError::Internal("a video job has no recorded length"))?;
        let resolution = facts
            .get("resolution")
            .and_then(Value::as_str)
            .ok_or(AppError::Internal("a video job has no recorded resolution"))?
            .to_owned();
        Ok(Source {
            id: row.job.to_string(),
            group,
            provider_id: ProviderResourceRef::new(open.reference.expose()),
            deployment: open.deployment,
            model,
            seconds,
            resolution,
        })
    }

    async fn dispatch(
        &self,
        principal: &Principal,
        request_id: RequestId,
        job: NewJob,
    ) -> Result<AsyncJobRow, AppError> {
        let snapshot = self.snapshot.load();
        let version = current_price_version(&snapshot)?;
        let priced_at = self.clock.now();
        let bound = service_bound(
            &snapshot,
            &job.deployment,
            &job.upstream_model,
            BTreeMap::from([(job.unit.clone(), Quantity::from_u64(job.seconds))]),
            version,
            priced_at,
        );
        let metadata = json!({
            "operation": job.operation,
            "model": job.model,
            "seconds": job.seconds,
            "resolution": job.resolution,
            "size": job.size,
            "source": job.source,
            "name": job.name,
        });
        let admission = JobAdmission::for_service(bound, (version, priced_at), metadata);
        self.jobs
            .create(
                &*self.endpoint,
                JobCreate {
                    principal,
                    request_id,
                    group: job.group,
                    deployment: &job.deployment,
                    req: &job.request,
                    admission,
                },
            )
            .await
    }

    /// Makes a character from a clip (`POST /v1/videos/characters`). It is metered by the seconds
    /// of the clip its own header declares: a clip whose length cannot be read is refused, and a
    /// model with no price for input video seconds is refused at admission.
    pub async fn create_character(
        &self,
        principal: &Principal,
        request_id: RequestId,
        upload: CharacterUpload,
    ) -> Result<video::Character, AppError> {
        let CharacterUpload { model, name, clip } = upload;
        if name.is_empty()
            || name.chars().count() > MAX_NAME_CHARS
            || name.chars().any(char::is_control)
        {
            return Err(invalid("name must be 1 to 256 characters without controls"));
        }
        let seconds = clip
            .duration_seconds
            .and_then(|length| length.ceil().to_u64())
            .filter(|seconds| *seconds > 0)
            .ok_or_else(|| invalid("the length of the video cannot be read"))?;
        let snapshot = self.snapshot.load();
        let (group, deployment, upstream_model) = self.serving(&snapshot, principal, &model)?;
        let row = self
            .dispatch(
                principal,
                request_id,
                NewJob {
                    group,
                    deployment,
                    request: VideoRequest::Character {
                        name: name.clone(),
                        clip,
                    },
                    model,
                    upstream_model,
                    unit: ServiceUnit::VideoInSeconds,
                    seconds,
                    resolution: None,
                    size: None,
                    operation: CHARACTER,
                    source: None,
                    name: Some(name.clone()),
                },
            )
            .await?;
        Ok(video::Character {
            id: row.job.to_string(),
            object: Some(CHARACTER.to_owned()),
            created_at: u64::try_from(row.created_at.as_second()).unwrap_or_default(),
            name,
            extra: Extra::new(),
        })
    }

    /// One character (`GET /v1/videos/characters/{id}`), read from the upstream that made it.
    /// What is not a character the caller owns is one `NotFound`.
    pub async fn character(
        &self,
        principal: &Principal,
        raw: &str,
    ) -> Result<video::Character, AppError> {
        let (row, open) = self.jobs.opened(JobKind::Video, raw, principal).await?;
        if !is_character(&open.metadata) {
            return Err(AppError::NotFound);
        }
        let port = self
            .endpoint
            .port(&open.deployment)
            .ok_or(AppError::ModelNotFound)?;
        let base = base_url(&open.deployment).map_err(AppError::Upstream)?;
        let view = view_of(&open.deployment, &base);
        let mut character = port
            .character_on(&view, &open.credentials, &open.reference)
            .await
            .map_err(AppError::Upstream)?;
        character.id = row.job.to_string();
        Ok(character)
    }

    /// One video (`GET /v1/videos/{id}`).
    pub async fn get(&self, principal: &Principal, raw: &str) -> Result<video::Video, AppError> {
        let found = self.jobs.get(&*self.endpoint, raw, principal).await?;
        self.view(principal, &found.row, found.live.as_ref()).await
    }

    /// The caller's videos (`GET /v1/videos`).
    pub async fn list(
        &self,
        principal: &Principal,
        after: Option<&str>,
        limit: Option<u32>,
    ) -> Result<video::VideoPage, AppError> {
        let limit = bounded_count(limit, 20, LIST_MAX, "limit")?;
        let take = usize::try_from(limit).unwrap_or(usize::MAX);
        let ask = limit.saturating_add(1);
        let mut rows = Vec::new();
        let mut cursor = after.map(str::to_owned);
        loop {
            let page = self
                .resources
                .list(principal, JobKind::Video.name(), cursor.as_deref(), ask)
                .await?;
            let exhausted = page.len() < usize::try_from(ask).unwrap_or(usize::MAX);
            cursor = page.last().map(|row| row.id.as_str().to_owned());
            rows.extend(page.into_iter().filter(|row| !is_character(&row.metadata)));
            if exhausted || rows.len() > take {
                break;
            }
        }
        let has_more = rows.len() > take;
        let mut data = Vec::new();
        for row in rows.iter().take(take) {
            data.push(self.get(principal, row.id.as_str()).await?);
        }
        Ok(video::VideoPage {
            object: Some("list".to_owned()),
            first_id: data
                .first()
                .map_or(Nullable::Null, |v| Nullable::Value(v.id.clone())),
            last_id: data
                .last()
                .map_or(Nullable::Null, |v| Nullable::Value(v.id.clone())),
            data,
            has_more: Some(has_more),
            extra: Extra::new(),
        })
    }

    /// Deletes a video that is over (`DELETE /v1/videos/{id}`).
    pub async fn delete(&self, principal: &Principal, raw: &str) -> Result<(), AppError> {
        self.jobs.delete(JobKind::Video, raw, principal).await
    }

    /// The bytes of a completed clip (`GET /v1/videos/{id}/content`).
    pub async fn content(
        &self,
        principal: &Principal,
        raw: &str,
    ) -> Result<BoxStream<'static, Result<Bytes, AppError>>, AppError> {
        let (row, open) = self.jobs.opened(JobKind::Video, raw, principal).await?;
        if is_character(&open.metadata) {
            return Err(AppError::NotFound);
        }
        if row.state != AsyncJobState::Finished || row.provider_status.as_deref() != Some(COMPLETED)
        {
            return Err(AppError::ResourceNotReady);
        }
        let port = self
            .endpoint
            .port(&open.deployment)
            .ok_or(AppError::ModelNotFound)?;
        let base = base_url(&open.deployment).map_err(AppError::Upstream)?;
        let view = view_of(&open.deployment, &base);
        let stream = port
            .content_on(&view, &open.credentials, &open.reference)
            .await
            .map_err(AppError::Upstream)?;
        Ok(stream.map_err(AppError::Upstream).boxed())
    }

    async fn view(
        &self,
        principal: &Principal,
        row: &AsyncJobRow,
        live: Option<&video::Video>,
    ) -> Result<video::Video, AppError> {
        let resource = self.resources.get(row.job.as_str(), principal).await?;
        if is_character(&resource.metadata) {
            return Err(AppError::NotFound);
        }
        let text = |key: &str| {
            resource
                .metadata
                .get(key)
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        let status = match live {
            Some(live) => sanitize_status(&live.status),
            None => row
                .provider_status
                .clone()
                .unwrap_or_else(|| "queued".to_owned()),
        };
        let mut extra = Extra::new();
        extra.insert("created_at".to_owned(), json!(row.created_at.as_second()));
        if let Some(error) = &row.last_error {
            extra.insert("last_error".to_owned(), json!(error));
        }
        Ok(video::Video {
            id: row.job.to_string(),
            status,
            object: Some("video".to_owned()),
            model: text("model"),
            size: text("size"),
            seconds: resource
                .metadata
                .get("seconds")
                .and_then(Value::as_u64)
                .map(|s| s.to_string()),
            progress: live.and_then(|v| v.progress),
            completed_at: Nullable::Null,
            extra,
        })
    }
}
