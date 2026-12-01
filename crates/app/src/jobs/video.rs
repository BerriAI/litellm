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
use litellm_ports::provider::{
    Call, CancelAck, JobPoll, ProviderId, ProviderJobRef, ProviderRegistry, ProviderResourceRef,
    UpstreamError, VideoRequest, upstream_model_of,
};
use litellm_ports::upload::{BodyStream, TEXT_FIELDS_BYTES, UploadParser};
use litellm_protocol::{Extra, Nullable, video};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::async_jobs::{
    AsyncJobService, Finalized, JobAdmission, JobCreate, JobEndpoint, JobTarget,
    authorize_deployment, current_price_version, resolve_group, sanitize_status, service_bound,
};
use crate::auth::Principal;
use crate::catalog::lookup;
use crate::config::{Snapshot, SnapshotHandle};
use crate::error::AppError;
use crate::resources::ManagedResourceService;
use crate::resources::files::{base_url, gateway_fault, view_of};
use crate::router::group_deployments;
use crate::uploads::{BodyLimits, UploadRoute};

const LIST_MAX: u32 = 100;
const COMPLETED: &str = "completed";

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
    seconds: u64,
    resolution: String,
    size: Option<String>,
    operation: &'static str,
    source: Option<String>,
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

    /// The create request of a multipart body that carries text fields only. A file part is
    /// refused: the reference clip of a new video is not forwarded by this gateway.
    pub async fn form(
        &self,
        headers: &HeaderMap,
        body: BodyStream,
    ) -> Result<video::CreateRequest, AppError> {
        let limits = self.limits.upload_limits(UploadRoute::Videos, None);
        let mut source = self.parser.parse(headers, body, limits).await?;
        let fields = source.next_text_fields(TEXT_FIELDS_BYTES).await?;
        if source.next_file_part().await?.is_some() {
            return Err(invalid("an input_reference upload is not supported"));
        }
        let once = |name: &str| -> Result<Option<String>, AppError> {
            let mut all = fields.all(name);
            let first = all.next().map(str::to_owned);
            if all.next().is_some() {
                return Err(invalid("a field is repeated"));
            }
            Ok(first)
        };
        Ok(video::CreateRequest {
            prompt: once("prompt")?.ok_or_else(|| invalid("prompt is required"))?,
            model: once("model")?,
            seconds: once("seconds")?,
            size: once("size")?,
            extra: Extra::new(),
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

    /// Creates a new clip (`POST /v1/videos`).
    pub async fn create(
        &self,
        principal: &Principal,
        request_id: RequestId,
        req: video::CreateRequest,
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
        let (group, captured) = resolve_group(&snapshot, principal, &model)?;
        let candidates = group_deployments(&snapshot, principal, group);
        if candidates.is_empty() {
            return Err(AppError::ModelNotFound);
        }
        let deployment = candidates
            .into_iter()
            .find(|d| self.endpoint.port(d).is_some())
            .ok_or(AppError::ModelNotFound)?;
        self.declared(&deployment)?;
        let upstream_model = upstream_model_of(&deployment, captured.as_deref()).into_owned();
        let resolution = match &req.size {
            Some(size) => video_resolution(size).unwrap_or_default(),
            None => Self::dearest(&snapshot, &deployment, &upstream_model),
        };
        let size = req.size.clone();
        let mut provider = req;
        provider.model = Some(upstream_model.clone());
        self.dispatch(
            principal,
            request_id,
            NewJob {
                group,
                deployment,
                request: VideoRequest::Create(provider),
                model,
                upstream_model,
                seconds: u64::from(seconds),
                resolution,
                size,
                operation: "create",
                source: None,
            },
        )
        .await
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
        self.dispatch(
            principal,
            request_id,
            NewJob {
                group: base.group,
                deployment: base.deployment,
                request,
                model: base.model,
                upstream_model,
                seconds,
                resolution: base.resolution,
                size: None,
                operation,
                source: Some(base.id),
            },
        )
        .await
    }

    /// The finished clip `raw` names when the caller owns it, with the deployment that holds it.
    /// Every refusal, whoever the owner is, is one `NotFound`.
    async fn source(&self, principal: &Principal, raw: &str) -> Result<Source, AppError> {
        let (row, open) = self.jobs.opened(JobKind::Video, raw, principal).await?;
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
    ) -> Result<video::Video, AppError> {
        let snapshot = self.snapshot.load();
        let version = current_price_version(&snapshot)?;
        let priced_at = self.clock.now();
        let bound = service_bound(
            &snapshot,
            &job.deployment,
            &job.upstream_model,
            BTreeMap::from([(
                ServiceUnit::VideoOutSeconds {
                    resolution: VideoResolution::new(&job.resolution),
                },
                Quantity::from_u64(job.seconds),
            )]),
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
        });
        let admission = JobAdmission::for_service(bound, (version, priced_at), metadata);
        let row = self
            .jobs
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
            .await?;
        self.view(principal, &row, None).await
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
        let limit = limit.unwrap_or(20).clamp(1, LIST_MAX);
        let rows = self
            .resources
            .list(
                principal,
                JobKind::Video.name(),
                after,
                limit.saturating_add(1),
            )
            .await?;
        let take = usize::try_from(limit).unwrap_or(usize::MAX);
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
