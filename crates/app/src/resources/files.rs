//! Files (design §8.18.3 C, §8.18.6.4): upload as a streamed multipart body to every target
//! deployment at once, and the reads and deletes of the stored file by its gateway id.
//!
//! An upload is judged while it arrives. The part names, the file name, the declared type and
//! the first bytes must agree, the byte count that holds is the one counted here, and a batch
//! input file is parsed line by line on the way through. The reply is built from the gateway's
//! row, never from a provider's view, so no provider id reaches the client.

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use http::{HeaderMap, header};
use jiff::Timestamp;
use litellm_domain::admission::models::Resolution;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::jobs::bounds::{
    BatchLine, BoundError, BoundsAggregate, GroupBound, ModelCaps, is_stored_line_custom_id,
    line_bound,
};
use litellm_domain::router::{Timeouts, UpstreamErrorClass};
use litellm_domain::state::managed_resource::{MinBindings, ResourceState};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, Created, DeleteOutcome, DeploymentView, ProviderRegistry, ProviderResourceRef,
    ResolvedCredentials, Upload as ProviderUpload, UploadPart, UpstreamError, upstream_model_of,
};
use litellm_ports::resources::{Finish, ResourceRow};
use litellm_ports::tokenizer::Tokenizer;
use litellm_ports::upload::{
    BodyStream, FileBody, FilePart, FileSink, TEXT_FIELDS_BYTES, TextFields, UploadError,
    UploadParser,
};
use litellm_protocol::{Extra, Nullable, files};
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use super::vector_stores::{FileCopier, FileCopy};
use super::{Activation, BindingTarget, CreateSpec, ManagedResourceService, ResourceEndpoint};
use crate::auth::{AuthError, Principal, resolve_requested_model};
use crate::catalog::lookup;
use crate::config::{Snapshot, SnapshotHandle};
use crate::error::{AppError, bounded_count};
use crate::inference::CredentialResolver;
use crate::router::{deployment_row, group_deployments, group_row};
use crate::uploads::{
    BodyLimits, Fanout, FanoutEnd, FanoutSpec, FileCheck, SafeFilename, Tap, UploadRoute,
};

const KIND: &str = "file";
const PURPOSES: [&str; 6] = [
    "assistants",
    "batch",
    "fine-tune",
    "vision",
    "user_data",
    "evals",
];
const JSONL_PURPOSES: [&str; 3] = ["batch", "fine-tune", "evals"];
const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;
const MAX_LIST: u32 = 10_000;
const MIN_EXPIRY_SECONDS: i64 = 3_600;
const MAX_EXPIRY_SECONDS: i64 = 2_592_000;

/// Settings of the files service.
#[derive(Clone)]
pub struct FilesConfig {
    pub limits: BodyLimits,
    /// Bytes one owner may hold in files, the uploads in flight included.
    pub owner_quota_bytes: u64,
    /// Uploads this instance reads at once.
    pub max_concurrent_uploads: usize,
    /// The fewest bytes one token can stand for when no trusted tokenizer counts a batch line.
    pub min_bytes_per_token: NonZeroU64,
    /// The output a batch line is bounded by when neither the line nor the catalog gives one.
    pub default_max_output_tokens: u64,
    /// Counts the input of a batch line when the operator trusts it for the models served.
    pub tokenizer: Option<Arc<dyn Tokenizer>>,
    pub provider_timeouts: Timeouts,
    pub provider_budget: Duration,
}

impl Default for FilesConfig {
    fn default() -> FilesConfig {
        FilesConfig {
            limits: BodyLimits::default(),
            owner_quota_bytes: 100 * 1024 * 1024 * 1024,
            max_concurrent_uploads: 64,
            min_bytes_per_token: NonZeroU64::MIN,
            default_max_output_tokens: 128_000,
            tokenizer: None,
            provider_timeouts: Timeouts::default(),
            provider_budget: Duration::from_secs(3600),
        }
    }
}

/// The bounds a batch input file leaves behind, written by the tap and read by `finish`.
type BoundsSlot = Arc<Mutex<Option<Vec<GroupBound>>>>;

/// The validated lines of a batch input file, kept for the upstreams that take them inline.
type LinesSlot = Arc<Mutex<Option<Vec<u8>>>>;

/// One file creation as the resource service passes it to every target deployment.
pub struct FileCreate {
    fields: files::CreateRequest,
    fanout: Arc<Fanout>,
    filename: SafeFilename,
    content_type: String,
    provider: Option<String>,
    quota: u64,
    bounds: BoundsSlot,
}

/// The provider calls of files, per deployment.
pub struct FilesEndpoint {
    providers: Arc<ProviderRegistry>,
    credentials: Arc<dyn CredentialResolver>,
    timeouts: Timeouts,
    budget: Duration,
}

impl FilesEndpoint {
    pub fn new(
        providers: Arc<ProviderRegistry>,
        credentials: Arc<dyn CredentialResolver>,
        timeouts: Timeouts,
        budget: Duration,
    ) -> FilesEndpoint {
        FilesEndpoint {
            providers,
            credentials,
            timeouts,
            budget,
        }
    }

    fn files_port(
        &self,
        row: &DeploymentRow,
    ) -> Option<Arc<dyn litellm_ports::provider::FilesProvider>> {
        self.providers
            .get(&litellm_ports::provider::ProviderId(row.provider.clone()))
            .and_then(|ports| ports.families.files.clone())
    }

    async fn credentials_of(
        &self,
        row: &DeploymentRow,
    ) -> Result<ResolvedCredentials, UpstreamError> {
        self.credentials.resolve(row, None).await.map_err(|error| {
            tracing::error!(event = "files_credentials_failed", deployment = %row.id, %error);
            gateway_fault(UpstreamErrorClass::Auth)
        })
    }

    fn takes_stored_lines(&self, row: &DeploymentRow) -> bool {
        self.providers
            .get(&litellm_ports::provider::ProviderId(row.provider.clone()))
            .and_then(|ports| ports.families.batches.clone())
            .is_some_and(|port| port.takes_stored_lines())
    }

    /// The bytes of the file on one deployment.
    pub async fn content_on(
        &self,
        target: &BindingTarget<'_>,
        provider: &ProviderResourceRef,
    ) -> Result<BoxStream<'static, Result<Bytes, UpstreamError>>, UpstreamError> {
        let port = self
            .files_port(target.deployment)
            .ok_or_else(|| gateway_fault(UpstreamErrorClass::BadRequest))?;
        let credentials = self.credentials_of(target.deployment).await?;
        let base = base_url(target.deployment)?;
        let view = view_of(target.deployment, &base);
        port.content_on(&view, &credentials, provider).await
    }
}

pub(crate) fn gateway_fault(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

pub(crate) fn base_url(row: &DeploymentRow) -> Result<url::Url, UpstreamError> {
    match &row.endpoint {
        litellm_domain::router::policy::Endpoint::Url { base_url } => Ok(base_url.clone()),
        litellm_domain::router::policy::Endpoint::K8sService(service) => service
            .service_url()
            .map_err(|_| gateway_fault(UpstreamErrorClass::Connection)),
    }
}

pub(crate) fn view_of<'a>(row: &'a DeploymentRow, base: &'a url::Url) -> DeploymentView<'a> {
    DeploymentView {
        row,
        captured_model: None,
        base_url: base,
        provider_params: &row.params.provider,
        flags: None,
    }
}

impl ResourceEndpoint for FilesEndpoint {
    type Create = FileCreate;
    type Update = ();
    type View = files::File;
    const KIND: &'static str = KIND;
    const PREFIX: &'static str = "file";

    fn select_targets(&self, targets: Vec<DeploymentRow>, req: &FileCreate) -> Vec<DeploymentRow> {
        let chosen: Vec<DeploymentRow> = targets
            .into_iter()
            .filter(|row| req.provider.as_deref().is_none_or(|p| row.provider == p))
            .filter(|row| self.files_port(row).is_some())
            .collect();
        let ids: Vec<DeploymentId> = chosen.iter().map(|row| row.id).collect();
        req.fanout.expect(&ids);
        chosen
    }

    fn byte_quota(&self, req: &FileCreate) -> Option<u64> {
        Some(req.quota)
    }

    fn finish(&self, req: &FileCreate) -> Result<Option<Finish>, AppError> {
        let bytes = req
            .fanout
            .completed_bytes()
            .ok_or(AppError::Internal("the upload did not complete"))?;
        let bounds = req
            .bounds
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .unwrap_or_default();
        Ok(Some(Finish { bytes, bounds }))
    }

    fn create_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        req: &'a FileCreate,
    ) -> BoxFuture<'a, Result<Created<files::File>, UpstreamError>> {
        Box::pin(async move {
            let row = target.deployment;
            let body = req.fanout.take(row.id);
            let port = self
                .files_port(row)
                .ok_or_else(|| gateway_fault(UpstreamErrorClass::BadRequest))?;
            let body = body.ok_or_else(|| gateway_fault(UpstreamErrorClass::Server))?;
            let credentials = self.credentials_of(row).await?;
            let base = base_url(row)?;
            let view = view_of(row, &base);
            let span = tracing::info_span!("provider.files.create", deployment = %row.id);
            let call = Call {
                request: ProviderUpload {
                    fields: req.fields.clone(),
                    files: vec![UploadPart {
                        field: "file".to_owned(),
                        filename: Some(req.filename.as_str().to_owned()),
                        content_type: Some(req.content_type.clone()),
                        body,
                    }],
                },
                deployment: &view,
                credentials: &credentials,
                timeouts: self.timeouts,
                request_budget: std::time::Instant::now() + self.budget,
                cancel: CancellationToken::new(),
                span: &span,
                attempt_index: 0,
                session_id: None,
                client_headers: litellm_ports::provider::ClientHeaders::default(),
            };
            port.create_on(call).await
        })
    }

    fn get_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<files::File, UpstreamError>> {
        Box::pin(async move {
            let port = self
                .files_port(target.deployment)
                .ok_or_else(|| gateway_fault(UpstreamErrorClass::BadRequest))?;
            let credentials = self.credentials_of(target.deployment).await?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            port.get_on(&view, &credentials, provider).await
        })
    }

    fn update_on<'a>(
        &'a self,
        _: &'a BindingTarget<'a>,
        _: &'a ProviderResourceRef,
        _: &'a (),
    ) -> BoxFuture<'a, Result<files::File, UpstreamError>> {
        Box::pin(std::future::ready(Err(gateway_fault(
            UpstreamErrorClass::BadRequest,
        ))))
    }

    fn delete_on<'a>(
        &'a self,
        target: &'a BindingTarget<'a>,
        provider: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        Box::pin(async move {
            let port = self
                .files_port(target.deployment)
                .ok_or_else(|| gateway_fault(UpstreamErrorClass::BadRequest))?;
            let credentials = self.credentials_of(target.deployment).await?;
            let base = base_url(target.deployment)?;
            let view = view_of(target.deployment, &base);
            port.delete_on(&view, &credentials, provider).await
        })
    }
}

struct CopyFacts<'a> {
    purpose: &'a str,
    bytes: u64,
    check: FileCheck,
}

fn copy_facts(row: &ResourceRow) -> Option<CopyFacts<'_>> {
    if row.kind != KIND || row.state != ResourceState::Active {
        return None;
    }
    let purpose = row.purpose.as_deref()?;
    let text = |key: &str| row.metadata.get(key).and_then(Value::as_str);
    let route = if purpose == "batch" {
        UploadRoute::FilesBatch
    } else {
        UploadRoute::FilesCreate
    };
    let check = FileCheck::of(route, text("filename"), text("content_type")).ok()?;
    Some(CopyFacts {
        purpose,
        bytes: row.bytes?,
        check,
    })
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn relay(mut content: BoxStream<'static, Result<Bytes, UpstreamError>>, sink: FileSink) {
    while let Some(item) = content.next().await {
        let item = item.map_err(|_| UploadError::Read);
        let failed = item.is_err();
        if !sink.send(item).await || failed {
            return;
        }
    }
}

impl FilesEndpoint {
    async fn copy_file(&self, job: FileCopy<'_>) -> Result<ProviderResourceRef, UpstreamError> {
        let FileCopy {
            row,
            source,
            file,
            onto,
        } = job;
        let refused = || gateway_fault(UpstreamErrorClass::BadRequest);
        let scoped = |target: &BindingTarget<'_>| {
            target.org == row.owner.org
                && target
                    .deployment
                    .owner_org
                    .is_none_or(|owner| owner == row.owner.org)
        };
        let facts = copy_facts(row).filter(|_| scoped(source) && scoped(onto));
        let facts = facts.ok_or_else(refused)?;
        let port = self.files_port(onto.deployment).ok_or_else(refused)?;
        let credentials = self.credentials_of(onto.deployment).await?;
        let base = base_url(onto.deployment)?;
        let view = view_of(onto.deployment, &base);
        let content = self.content_on(source, file).await?;
        let (sink, body) = FileBody::channel();
        let fanout = Fanout::new(
            body,
            FanoutSpec {
                check: facts.check.clone(),
                max_bytes: facts.bytes,
                tap: None,
            },
        );
        fanout.expect(&[onto.deployment.id]);
        let part = fanout
            .take(onto.deployment.id)
            .ok_or_else(|| gateway_fault(UpstreamErrorClass::Server))?;
        let _relay = AbortOnDrop(tokio::spawn(relay(content, sink)));
        let span = tracing::info_span!("provider.files.copy", deployment = %onto.deployment.id);
        let created = port
            .create_on(Call {
                request: ProviderUpload {
                    fields: files::CreateRequest {
                        purpose: facts.purpose.to_owned(),
                        expires_after: None,
                        extra: Extra::default(),
                    },
                    files: vec![UploadPart {
                        field: "file".to_owned(),
                        filename: Some(facts.check.filename.as_str().to_owned()),
                        content_type: Some(facts.check.content_type.clone()),
                        body: part,
                    }],
                },
                deployment: &view,
                credentials: &credentials,
                timeouts: self.timeouts,
                request_budget: std::time::Instant::now() + self.budget,
                cancel: CancellationToken::new(),
                span: &span,
                attempt_index: 0,
                session_id: None,
                client_headers: litellm_ports::provider::ClientHeaders::default(),
            })
            .await?;
        match fanout.take_end() {
            Some(FanoutEnd::Complete { bytes }) if bytes == facts.bytes => Ok(created.reference),
            _ => {
                tracing::error!(event = "file_copy_content_mismatch", deployment = %onto.deployment.id);
                if let Err(error) =
                    ResourceEndpoint::delete_on(self, onto, &created.reference).await
                {
                    tracing::error!(event = "file_copy_orphaned", deployment = %onto.deployment.id,
                        class = ?error.class);
                }
                Err(gateway_fault(UpstreamErrorClass::Server))
            }
        }
    }
}

impl FileCopier for FilesEndpoint {
    fn copy<'a>(
        &'a self,
        job: FileCopy<'a>,
    ) -> BoxFuture<'a, Result<ProviderResourceRef, UpstreamError>> {
        Box::pin(self.copy_file(job))
    }

    fn discard<'a>(
        &'a self,
        onto: &'a BindingTarget<'a>,
        copy: &'a ProviderResourceRef,
    ) -> BoxFuture<'a, Result<DeleteOutcome, UpstreamError>> {
        ResourceEndpoint::delete_on(self, onto, copy)
    }
}

/// What one upload brings besides the body.
pub struct FileUpload<'a> {
    pub principal: Arc<Principal>,
    pub headers: &'a HeaderMap,
    pub body: BodyStream,
    /// The provider of a `/{provider}/v1/files` alias.
    pub provider: Option<&'a str>,
    /// What the caller's team caps one file at, if it caps it.
    pub team_cap: Option<u64>,
}

/// A file the gateway holds as a stream of bytes rather than as a multipart body.
pub struct ByteUpload {
    pub principal: Arc<Principal>,
    pub filename: String,
    pub content_type: Option<String>,
    pub body: BodyStream,
    pub purpose: String,
    /// The groups whose deployments hold the file.
    pub groups: Vec<ModelGroupId>,
    /// The length the source announces, when it does.
    pub declared_length: Option<u64>,
    pub team_cap: Option<u64>,
}

/// What the two upload entries differ in when they store a part.
struct StoreOpts<'a> {
    declared: Option<u64>,
    team_cap: Option<u64>,
    provider: Option<&'a str>,
}

/// A stored file and the batch lines its tap kept.
struct Stored {
    record: ResourceRow,
    lines: LinesSlot,
    keeps_lines: bool,
}

struct Plan {
    purpose: String,
    route: UploadRoute,
    groups: Vec<ModelGroupId>,
    expires_at: Option<Timestamp>,
    request: files::CreateRequest,
}

/// The files use cases over the managed resources.
pub struct FilesService {
    resources: Arc<ManagedResourceService>,
    endpoint: Arc<FilesEndpoint>,
    parser: Arc<dyn UploadParser>,
    snapshot: SnapshotHandle,
    clock: Arc<dyn Clock>,
    cfg: FilesConfig,
    slots: Arc<Semaphore>,
}

impl FilesService {
    pub fn new(
        resources: Arc<ManagedResourceService>,
        endpoint: Arc<FilesEndpoint>,
        parser: Arc<dyn UploadParser>,
        snapshot: SnapshotHandle,
        clock: Arc<dyn Clock>,
        cfg: FilesConfig,
    ) -> FilesService {
        FilesService {
            slots: Arc::new(Semaphore::new(cfg.max_concurrent_uploads)),
            resources,
            endpoint,
            parser,
            snapshot,
            clock,
            cfg,
        }
    }

    fn upload_slot(&self) -> Result<tokio::sync::OwnedSemaphorePermit, AppError> {
        Arc::clone(&self.slots)
            .try_acquire_owned()
            .map_err(|_| AppError::EdgeRateLimited {
                retry_after: Some(Duration::from_secs(1)),
            })
    }

    /// Stores the uploaded file on every target of its placement.
    pub async fn upload(&self, up: FileUpload<'_>) -> Result<files::File, AppError> {
        let _slot = self.upload_slot()?;
        let limits = self
            .cfg
            .limits
            .upload_limits(UploadRoute::FilesCreate, up.team_cap);
        let mut source = self.parser.parse(up.headers, up.body, limits).await?;
        let fields = source.next_text_fields(TEXT_FIELDS_BYTES).await?;
        let plan = self.plan(&up.principal, &fields)?;
        let part = source
            .next_file_part()
            .await?
            .ok_or_else(|| invalid("the file part is missing"))?;
        let stored = self
            .store(
                &up.principal,
                plan,
                part,
                StoreOpts {
                    declared: declared_length(up.headers),
                    team_cap: up.team_cap,
                    provider: up.provider,
                },
            )
            .await?;
        let trailing = match source.next_file_part().await {
            Ok(None) => None,
            Ok(Some(_)) => Some(UploadError::TooManyFiles { limit: 1 }),
            Err(error) => Some(error),
        };
        if let Some(error) = trailing {
            self.resources
                .delete(stored.record.id.as_str(), &up.principal)
                .await?;
            return Err(error.into());
        }
        if stored.keeps_lines {
            self.keep_lines(&stored.record, &stored.lines, &up.principal)
                .await?;
        }
        Ok(file_object(&stored.record))
    }

    /// Stores a file the gateway already holds as a stream of bytes, on every target of the
    /// groups named, under the same checks, limits, quota and placement as a multipart upload:
    /// both entries share [`FilesService::store`].
    pub async fn upload_bytes(&self, up: ByteUpload) -> Result<files::File, AppError> {
        let _slot = self.upload_slot()?;
        if !PURPOSES.contains(&up.purpose.as_str()) || up.purpose == "batch" {
            return Err(invalid("purpose is not supported for a byte upload"));
        }
        if up.groups.is_empty() {
            return Err(invalid("a byte upload needs at least one target group"));
        }
        let plan = Plan {
            request: files::CreateRequest {
                purpose: up.purpose.clone(),
                expires_after: None,
                extra: Extra::default(),
            },
            purpose: up.purpose,
            route: UploadRoute::FilesCreate,
            groups: up.groups,
            expires_at: None,
        };
        let (sink, body) = FileBody::channel();
        let mut source = up.body;
        tokio::spawn(async move {
            while let Some(item) = source.next().await {
                let item = item.map_err(|_| UploadError::Read);
                if !sink.send(item).await {
                    break;
                }
            }
        });
        let part = FilePart {
            name: "file".to_owned(),
            filename: Some(up.filename),
            content_type: up.content_type,
            body,
        };
        let stored = self
            .store(
                &up.principal,
                plan,
                part,
                StoreOpts {
                    declared: up.declared_length,
                    team_cap: up.team_cap,
                    provider: None,
                },
            )
            .await?;
        Ok(file_object(&stored.record))
    }

    /// The one implementation of storing a file part: the checks while it arrives, the quota, the
    /// fan-out to every target and the managed record. Both upload entries call it.
    async fn store(
        &self,
        principal: &Arc<Principal>,
        plan: Plan,
        part: FilePart,
        opts: StoreOpts<'_>,
    ) -> Result<Stored, AppError> {
        let check = FileCheck::of(
            plan.route,
            part.filename.as_deref(),
            part.content_type.as_deref(),
        )?;
        if JSONL_PURPOSES.contains(&plan.purpose.as_str()) && check.extension() != "jsonl" {
            return Err(AppError::UnsupportedMediaType);
        }
        let limit = self.cfg.limits.resolve(plan.route, opts.team_cap);
        let reserved = opts
            .declared
            .map_or(limit.file_bytes, |declared| declared.min(limit.file_bytes))
            .max(1);
        let bounds = BoundsSlot::default();
        let lines = LinesSlot::default();
        let stored_line_groups = if plan.purpose == "batch" {
            self.stored_line_groups(principal, &plan.groups)
        } else {
            Vec::new()
        };
        let keeps_lines = !stored_line_groups.is_empty();
        let tap = (plan.purpose == "batch").then(|| {
            self.jsonl_tap(
                principal,
                limit.max_lines,
                &bounds,
                keeps_lines.then_some(&lines),
                stored_line_groups,
            )
        });
        let fanout = Fanout::new(
            part.body,
            FanoutSpec {
                check: check.clone(),
                max_bytes: reserved,
                tap,
            },
        );
        let create = FileCreate {
            fields: plan.request,
            fanout: Arc::clone(&fanout),
            filename: check.filename.clone(),
            content_type: check.content_type.clone(),
            provider: opts.provider.map(str::to_owned),
            quota: self.cfg.owner_quota_bytes,
            bounds,
        };
        let spec = CreateSpec {
            groups: plan.groups,
            min: MinBindings::All,
            purpose: Some(plan.purpose),
            metadata: json!({
                "filename": check.filename.as_str(),
                "content_type": check.content_type,
            }),
            bytes: Some(reserved),
            expires_at: plan.expires_at,
            parent: None,
            activation: Activation::Now,
        };
        let created = self
            .resources
            .create(&*self.endpoint, principal, spec, &create)
            .await;
        match created {
            Ok(provisioned) => Ok(Stored {
                record: provisioned.record,
                lines,
                keeps_lines,
            }),
            Err(error) => Err(rejection(&fanout).unwrap_or(error)),
        }
    }

    fn stored_line_groups(
        &self,
        principal: &Principal,
        groups: &[ModelGroupId],
    ) -> Vec<ModelGroupId> {
        let snapshot = self.snapshot.load();
        groups
            .iter()
            .copied()
            .filter(|group| {
                group_deployments(&snapshot, principal, *group)
                    .iter()
                    .any(|row| self.endpoint.takes_stored_lines(row))
            })
            .collect()
    }

    /// Keeps the lines the tap validated; a file whose lines cannot be kept is deleted, since a
    /// batch on an upstream that takes its requests inline could never be created from it.
    async fn keep_lines(
        &self,
        file: &ResourceRow,
        slot: &LinesSlot,
        principal: &Principal,
    ) -> Result<(), AppError> {
        let kept = slot.lock().unwrap_or_else(PoisonError::into_inner).take();
        let stored = match kept {
            Some(lines) => self.resources.put_batch_input(file, &lines).await,
            None => Err(AppError::Internal("the batch lines were not kept")),
        };
        if let Err(error) = stored {
            self.resources.delete(file.id.as_str(), principal).await?;
            return Err(error);
        }
        Ok(())
    }

    fn plan(&self, principal: &Principal, fields: &TextFields) -> Result<Plan, AppError> {
        let purpose = fields
            .get("purpose")
            .filter(|purpose| PURPOSES.contains(purpose))
            .ok_or_else(|| invalid("purpose is missing or not supported"))?
            .to_owned();
        let route = if purpose == "batch" {
            UploadRoute::FilesBatch
        } else {
            UploadRoute::FilesCreate
        };
        let snapshot = self.snapshot.load();
        let groups = target_groups(&snapshot, principal, fields)?;
        let (expires_after, expires_at) = self.expiry(fields)?;
        Ok(Plan {
            request: files::CreateRequest {
                purpose: purpose.clone(),
                expires_after,
                extra: Extra::default(),
            },
            purpose,
            route,
            groups,
            expires_at,
        })
    }

    fn expiry(&self, fields: &TextFields) -> Result<(Option<Value>, Option<Timestamp>), AppError> {
        let anchor = fields.get("expires_after[anchor]");
        let seconds = fields.get("expires_after[seconds]");
        let (Some(anchor), Some(seconds)) = (anchor, seconds) else {
            return match (anchor, seconds) {
                (None, None) => Ok((None, None)),
                _ => Err(invalid("expires_after needs an anchor and seconds")),
            };
        };
        let seconds: i64 = seconds
            .parse()
            .ok()
            .filter(|s| (MIN_EXPIRY_SECONDS..=MAX_EXPIRY_SECONDS).contains(s))
            .ok_or_else(|| invalid("expires_after seconds is out of range"))?;
        if anchor != "created_at" {
            return Err(invalid("expires_after anchor must be created_at"));
        }
        let at = self
            .clock
            .now()
            .checked_add(jiff::SignedDuration::from_secs(seconds))
            .map_err(|_| invalid("expires_after seconds is out of range"))?;
        Ok((
            Some(json!({"anchor": anchor, "seconds": seconds})),
            Some(at),
        ))
    }

    fn jsonl_tap(
        &self,
        principal: &Arc<Principal>,
        max_lines: Option<u64>,
        slot: &BoundsSlot,
        keep: Option<&LinesSlot>,
        stored_line_groups: Vec<ModelGroupId>,
    ) -> Box<dyn Tap> {
        let computed_with = match &self.cfg.tokenizer {
            Some(tokenizer) => tokenizer.name().to_owned(),
            None => format!("min_bytes_per_token:{}", self.cfg.min_bytes_per_token),
        };
        Box::new(JsonlTap {
            buffer: Vec::new(),
            aggregate: Some(BoundsAggregate::new(
                max_lines.unwrap_or(litellm_domain::jobs::bounds::MAX_BATCH_LINES),
            )),
            snapshot: self.snapshot.load(),
            principal: Arc::clone(principal),
            slot: Arc::clone(slot),
            kept: keep.map(|slot| (Vec::new(), Arc::clone(slot))),
            stored_line_groups,
            number: 0,
            tokenizer: self.cfg.tokenizer.clone(),
            min_bytes_per_token: self.cfg.min_bytes_per_token,
            default_max_output: self.cfg.default_max_output_tokens,
            computed_with,
        })
    }

    /// The file `raw` names when the caller may see it.
    pub async fn get(&self, raw: &str, principal: &Principal) -> Result<files::File, AppError> {
        Ok(file_object(&self.file_row(raw, principal).await?))
    }

    async fn file_row(&self, raw: &str, principal: &Principal) -> Result<ResourceRow, AppError> {
        let row = self.resources.get(raw, principal).await?;
        if row.kind == KIND {
            Ok(row)
        } else {
            Err(AppError::NotFound)
        }
    }

    /// The files the caller may see, from the cursor, at most `limit` (`MAX_LIST` when none is
    /// asked for; a limit outside 1..=`MAX_LIST` is refused, never clamped).
    pub async fn list(
        &self,
        principal: &Principal,
        after: Option<&str>,
        limit: Option<u32>,
        purpose: Option<&str>,
    ) -> Result<files::FilePage, AppError> {
        let limit = bounded_count(limit, MAX_LIST, MAX_LIST, "limit")?;
        let wanted = usize::try_from(limit).unwrap_or(usize::MAX);
        let mut cursor = after.map(str::to_owned);
        let mut found: Vec<ResourceRow> = Vec::new();
        loop {
            let page = self
                .resources
                .list(principal, KIND, cursor.as_deref(), limit.saturating_add(1))
                .await?;
            cursor = page.last().map(|row| row.id.to_string());
            let exhausted = page.len() <= wanted;
            found.extend(
                page.into_iter()
                    .filter(|row| purpose.is_none_or(|p| row.purpose.as_deref() == Some(p))),
            );
            if found.len() > wanted || exhausted || cursor.is_none() {
                break;
            }
        }
        let has_more = found.len() > wanted;
        found.truncate(wanted);
        let data: Vec<files::File> = found.iter().map(file_object).collect();
        Ok(files::FilePage {
            object: Some("list".to_owned()),
            first_id: data
                .first()
                .map_or(Nullable::Null, |f| Nullable::Value(f.id.clone())),
            last_id: data
                .last()
                .map_or(Nullable::Null, |f| Nullable::Value(f.id.clone())),
            data,
            has_more: Some(has_more),
            extra: Extra::default(),
        })
    }

    pub async fn delete(
        &self,
        raw: &str,
        principal: &Principal,
    ) -> Result<files::DeleteResponse, AppError> {
        let row = self.file_row(raw, principal).await?;
        self.resources.delete(row.id.as_str(), principal).await?;
        Ok(files::DeleteResponse {
            id: row.id.to_string(),
            deleted: true,
            object: Some("file".to_owned()),
            extra: Extra::default(),
        })
    }

    /// The bytes of the file, read from the first active binding that answers.
    pub async fn content(
        &self,
        raw: &str,
        principal: &Principal,
    ) -> Result<BoxStream<'static, Result<Bytes, AppError>>, AppError> {
        let row = self.file_row(raw, principal).await?;
        let refs = self
            .resources
            .resolve_refs(&[row.id.to_string()], principal)
            .await?;
        let resolved = refs.refs().first().ok_or(AppError::NotFound)?;
        let snapshot = self.snapshot.load();
        let mut last: Option<UpstreamError> = None;
        for binding in &resolved.bindings {
            let Some(provider) = binding.provider.as_ref() else {
                continue;
            };
            let Some(deployment) = deployment_row(&snapshot, row.owner.org, binding.deployment)
            else {
                continue;
            };
            let target = BindingTarget {
                deployment,
                org: row.owner.org,
            };
            match self.endpoint.content_on(&target, provider).await {
                Ok(stream) => {
                    return Ok(stream.map(|item| item.map_err(AppError::Upstream)).boxed());
                }
                Err(error) => last = Some(error),
            }
        }
        Err(last.map_or(AppError::ResourceNotReady, AppError::Upstream))
    }
}

fn invalid(reason: &str) -> AppError {
    AppError::InvalidRequest {
        reason: reason.to_owned(),
    }
}

fn declared_length(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .parse()
        .ok()
}

/// What refused the upload, when the bytes themselves were refused.
fn rejection(fanout: &Fanout) -> Option<AppError> {
    match fanout.take_end() {
        Some(FanoutEnd::Rejected(error)) => Some(error),
        Some(FanoutEnd::Complete { .. } | FanoutEnd::Abandoned) | None => None,
    }
}

fn target_groups(
    snapshot: &Snapshot,
    principal: &Principal,
    fields: &TextFields,
) -> Result<Vec<ModelGroupId>, AppError> {
    let names: Vec<&str> = fields
        .all("target_model_names")
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect();
    if names.is_empty() {
        return Err(invalid("target_model_names is required"));
    }
    let mut groups: Vec<ModelGroupId> = Vec::new();
    for name in names {
        let Resolution::Resolved(resolved) = resolve_requested_model(snapshot, principal, name)
        else {
            return Err(AppError::ModelNotFound);
        };
        if !groups.contains(&resolved.group) {
            groups.push(resolved.group);
        }
    }
    Ok(groups)
}

/// The file as the client sees it, built from the gateway's row.
fn file_object(row: &ResourceRow) -> files::File {
    let created = row.created_at.as_second();
    let mut extra = Extra::default();
    extra.insert("created_at".to_owned(), json!(created));
    files::File {
        id: row.id.to_string(),
        object: Some("file".to_owned()),
        bytes: row.bytes,
        filename: row
            .metadata
            .get("filename")
            .and_then(Value::as_str)
            .map(str::to_owned),
        purpose: row.purpose.clone(),
        status: Some(
            match row.state {
                ResourceState::Creating => "uploaded",
                _ => "processed",
            }
            .to_owned(),
        ),
        expires_at: row
            .expires_at
            .and_then(|at| u64::try_from(at.as_second()).ok())
            .map_or(Nullable::Absent, Nullable::Value),
        extra,
    }
}

struct LineModel {
    group: ModelGroupId,
    caps: ModelCaps,
}

/// Reads the lines of a batch input file as they pass: each must be a well-formed request to an
/// allowed endpoint, for a model the caller may use, with a `custom_id` no other line has. For a
/// model group with an upstream that takes its lines inline the `custom_id` must also be one that
/// upstream accepts, and the refusal names the line.
struct JsonlTap {
    buffer: Vec<u8>,
    aggregate: Option<BoundsAggregate>,
    snapshot: Arc<Snapshot>,
    principal: Arc<Principal>,
    slot: BoundsSlot,
    kept: Option<(Vec<u8>, LinesSlot)>,
    stored_line_groups: Vec<ModelGroupId>,
    number: u64,
    tokenizer: Option<Arc<dyn Tokenizer>>,
    min_bytes_per_token: NonZeroU64,
    default_max_output: u64,
    computed_with: String,
}

impl JsonlTap {
    fn model_of(&self, name: &str) -> Option<LineModel> {
        let Resolution::Resolved(resolved) =
            resolve_requested_model(&self.snapshot, &self.principal, name)
        else {
            return None;
        };
        group_row(&self.snapshot, &self.principal, resolved.group)?;
        let rows = group_deployments(&self.snapshot, &self.principal, resolved.group);
        let max_output = rows
            .iter()
            .filter_map(|row| {
                let entry = lookup(
                    self.snapshot.catalog_for(row.owner_org)?,
                    &row.provider,
                    &upstream_model_of(row, resolved.captured.as_deref()),
                )?;
                entry.capabilities.max_output_tokens
            })
            .max()
            .unwrap_or(self.default_max_output);
        Some(LineModel {
            group: resolved.group,
            caps: ModelCaps {
                max_output_tokens: max_output,
                min_bytes_per_token: self.min_bytes_per_token,
            },
        })
    }

    async fn counted(&self, line: &BatchLine) -> Option<u64> {
        let tokenizer = Arc::clone(self.tokenizer.as_ref()?);
        let text = line.text();
        tokio::task::spawn_blocking(move || tokenizer.count(&text).ok())
            .await
            .ok()
            .flatten()
    }

    async fn line(&mut self, raw: &[u8]) -> Result<(), AppError> {
        self.number += 1;
        let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
        if raw.iter().all(u8::is_ascii_whitespace) {
            return Ok(());
        }
        let line = BatchLine::parse(raw).map_err(bound_refusal)?;
        let model = self
            .model_of(&line.model)
            .ok_or(AppError::Auth(AuthError::Forbidden))?;
        if self.stored_line_groups.contains(&model.group)
            && !is_stored_line_custom_id(&line.custom_id)
        {
            return Err(invalid(&format!(
                "line {}: custom_id must be 1 to 64 characters of letters, digits, underscore or hyphen",
                self.number
            )));
        }
        let counted = self.counted(&line).await;
        let bound = line_bound(&line, counted, &model.caps);
        let aggregate = self
            .aggregate
            .as_mut()
            .ok_or(AppError::Internal("the batch file was already finished"))?;
        aggregate
            .push(&line, model.group, &bound)
            .map_err(bound_refusal)?;
        if let Some((lines, _)) = &mut self.kept {
            lines.extend_from_slice(raw);
            lines.push(b'\n');
        }
        Ok(())
    }
}

fn bound_refusal(error: BoundError) -> AppError {
    invalid(&error.to_string())
}

impl Tap for JsonlTap {
    fn feed<'a>(&'a mut self, chunk: &'a Bytes) -> BoxFuture<'a, Result<(), AppError>> {
        Box::pin(async move {
            self.buffer.extend_from_slice(chunk);
            while let Some(end) = self.buffer.iter().position(|byte| *byte == b'\n') {
                let mut line: Vec<u8> = self.buffer.drain(..=end).collect();
                line.pop();
                self.line(&line).await?;
            }
            if self.buffer.len() > MAX_LINE_BYTES {
                return Err(invalid("a line of the file is too long"));
            }
            Ok(())
        })
    }

    fn end(&mut self) -> BoxFuture<'_, Result<(), AppError>> {
        Box::pin(async move {
            let rest = std::mem::take(&mut self.buffer);
            self.line(&rest).await?;
            let aggregate = self
                .aggregate
                .take()
                .ok_or(AppError::Internal("the batch file was already finished"))?;
            let bounds = aggregate.finish(&self.computed_with);
            if bounds.is_empty() {
                return Err(invalid("the batch file has no requests"));
            }
            *self.slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(bounds);
            if let Some((lines, slot)) = self.kept.take() {
                *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(lines);
            }
            Ok(())
        })
    }
}
