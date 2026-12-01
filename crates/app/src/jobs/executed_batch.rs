//! Batches the gateway executes (design §8.18.3 D second row, §8.18.0, OD-12): when no deployment
//! that holds the input file has a batch port, the gateway reads the file and calls the model once
//! for each line.
//!
//! Every line is frozen as a call by the caller would be, so its model is authorized for that
//! caller and its bound is the bound of a single call. The lines are admitted in shards of at most
//! `shard` lines, one admission transaction each, all before the job exists: a shard that is
//! refused (a hard budget, a rate limit) abandons the shards before it and the whole batch fails.
//! The job is a zero-cost operation of its own, settled last by the poller once the run has
//! recorded its end in the job's metadata. A shard settles in one transaction when its lines have
//! ended, and a run that is lost leaves its dispatched lines to lease recovery.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream, StreamExt};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::billing::{
    ChargePolicy, OperationRole, SettlementBasis, SettlementContract, Slot, UsageOrigin,
};
use litellm_domain::ids::{ModelGroupId, RequestId};
use litellm_domain::jobs::bounds::{BatchEndpoint, BatchLine, BoundError, MAX_BATCH_LINES};
use litellm_domain::jobs::{JobKind, JobTerminal};
use litellm_domain::managed::ManagedId;
use litellm_domain::ratelimit::InputTokens;
use litellm_domain::resource::ResourceRef;
use litellm_domain::router::Timeouts;
use litellm_domain::usage::Usage;
use litellm_ports::async_jobs::{AsyncJobRepo, AsyncJobRow};
use litellm_ports::billing::{OperationKey, SettleItem};
use litellm_ports::clock::Clock;
use litellm_ports::config::DeploymentRow;
use litellm_ports::provider::{
    Call, CancelAck, JobPoll, ProviderJobRef, ProviderRegistry, Upload, UploadPart, UpstreamError,
};
use litellm_ports::resources::{MetadataPatch, ResourceRepo};
use litellm_protocol::batches::{self, RequestCounts};
use litellm_protocol::{Extra, Nullable, files};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use super::async_jobs::{
    AsyncJobService, Finalized, JobAdmission, JobCreate, JobEndpoint, JobTarget,
};
use super::batches::{ERROR_ROLE, OUTPUT_ROLE, file_spec, reserve_enqueued};
use crate::admission::{AdmissionShape, CallPlan, PlannedOp, Ticket};
use crate::auth::{AuthError, Principal};
use crate::config::SnapshotHandle;
use crate::error::AppError;
use crate::inference::{
    BatchLinePort, CallAdmission, CredentialResolver, FrozenLine, LineFacts, LineOp, LineResult,
    price_version, settle_with_retries, zero_bound,
};
use crate::resources::files::{FilesService, base_url, gateway_fault, view_of};
use litellm_domain::router::UpstreamErrorClass;

const RUN_KEY: &str = "gateway_run";
const OUTPUT_NAME: &str = "batch_output.jsonl";
const ERROR_NAME: &str = "batch_errors.jsonl";
const PATCH_ATTEMPTS: u32 = 5;
const ONE_DAY: Duration = Duration::from_secs(24 * 3600);

/// Settings of gateway-executed batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutedBatchConfig {
    /// The most lines one admission transaction takes (`executed_batch_shard`).
    pub shard: NonZeroUsize,
    /// Lines called at once.
    pub concurrency: NonZeroUsize,
    /// Lines frozen at once while the batch is created.
    pub freeze_concurrency: NonZeroUsize,
    /// How often a run looks for a cancel of its job.
    pub cancel_poll: Duration,
    /// How many times a ledger write that PostgreSQL did not confirm is retried.
    pub settle_retries: u32,
    /// The most bytes of input file a run reads.
    pub max_input_bytes: u64,
    /// The most bytes one line may have.
    pub max_line_bytes: usize,
}

impl Default for ExecutedBatchConfig {
    fn default() -> ExecutedBatchConfig {
        ExecutedBatchConfig {
            shard: NonZeroUsize::new(1000).unwrap_or(NonZeroUsize::MIN),
            concurrency: NonZeroUsize::new(8).unwrap_or(NonZeroUsize::MIN),
            freeze_concurrency: NonZeroUsize::new(16).unwrap_or(NonZeroUsize::MIN),
            cancel_poll: Duration::from_secs(2),
            settle_retries: 3,
            max_input_bytes: 200 * 1024 * 1024,
            max_line_bytes: 4 * 1024 * 1024,
        }
    }
}

/// The bytes of a batch input file, read for its caller.
pub trait BatchInput: Send + Sync {
    fn content<'a>(
        &'a self,
        file: &'a str,
        principal: &'a Principal,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<Bytes, AppError>>, AppError>>;
}

impl BatchInput for FilesService {
    fn content<'a>(
        &'a self,
        file: &'a str,
        principal: &'a Principal,
    ) -> BoxFuture<'a, Result<BoxStream<'static, Result<Bytes, AppError>>, AppError>> {
        Box::pin(FilesService::content(self, file, principal))
    }
}

/// Where the results of a run are stored: a file on the deployment that holds the input.
pub trait BatchOutput: Send + Sync {
    /// Whether the deployment can store a file.
    fn serves(&self, deployment: &DeploymentRow) -> bool;

    /// Stores `body` as a file on `deployment` and returns the provider's id of it.
    fn put<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        name: &'a str,
        body: Bytes,
    ) -> BoxFuture<'a, Result<litellm_ports::provider::ProviderResourceRef, UpstreamError>>;
}

/// [`BatchOutput`] over the files port of the deployment's provider.
pub struct ProviderOutput {
    providers: Arc<ProviderRegistry>,
    credentials: Arc<dyn CredentialResolver>,
    timeouts: Timeouts,
    budget: Duration,
}

impl ProviderOutput {
    pub fn new(
        providers: Arc<ProviderRegistry>,
        credentials: Arc<dyn CredentialResolver>,
        timeouts: Timeouts,
        budget: Duration,
    ) -> ProviderOutput {
        ProviderOutput {
            providers,
            credentials,
            timeouts,
            budget,
        }
    }

    fn port(&self, row: &DeploymentRow) -> Option<Arc<dyn litellm_ports::provider::FilesProvider>> {
        self.providers
            .get(&litellm_ports::provider::ProviderId(row.provider.clone()))
            .and_then(|ports| ports.families.files.clone())
    }
}

impl BatchOutput for ProviderOutput {
    fn serves(&self, deployment: &DeploymentRow) -> bool {
        self.port(deployment).is_some()
    }

    fn put<'a>(
        &'a self,
        deployment: &'a DeploymentRow,
        name: &'a str,
        body: Bytes,
    ) -> BoxFuture<'a, Result<litellm_ports::provider::ProviderResourceRef, UpstreamError>> {
        Box::pin(async move {
            let port = self
                .port(deployment)
                .ok_or_else(|| gateway_fault(UpstreamErrorClass::BadRequest))?;
            let credentials =
                self.credentials
                    .resolve(deployment, None)
                    .await
                    .map_err(|error| {
                        tracing::error!(event = "batch_output_credentials_failed",
                        deployment = %deployment.id, %error);
                        gateway_fault(UpstreamErrorClass::Auth)
                    })?;
            let base = base_url(deployment)?;
            let view = view_of(deployment, &base);
            let span = tracing::info_span!("provider.files.create", deployment = %deployment.id);
            let call = Call {
                request: Upload {
                    fields: files::CreateRequest {
                        purpose: "batch".to_owned(),
                        expires_after: None,
                        extra: Extra::default(),
                    },
                    files: vec![UploadPart {
                        field: "file".to_owned(),
                        filename: Some(name.to_owned()),
                        content_type: Some("application/jsonl".to_owned()),
                        body: stream::once(std::future::ready(Ok(body))).boxed(),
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
            port.create_on(call).await.map(|created| created.reference)
        })
    }
}

/// The line pipelines of the endpoints a gateway-executed batch serves.
pub struct LinePorts {
    pub chat: Arc<dyn BatchLinePort>,
    pub completions: Arc<dyn BatchLinePort>,
    pub embeddings: Arc<dyn BatchLinePort>,
    pub responses: Arc<dyn BatchLinePort>,
}

impl LinePorts {
    fn of(&self, endpoint: BatchEndpoint) -> Option<&Arc<dyn BatchLinePort>> {
        match endpoint {
            BatchEndpoint::ChatCompletions => Some(&self.chat),
            BatchEndpoint::Completions => Some(&self.completions),
            BatchEndpoint::Embeddings => Some(&self.embeddings),
            BatchEndpoint::Responses => Some(&self.responses),
            BatchEndpoint::Moderations => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RunEnd {
    Completed,
    Cancelled,
    Failed,
}

impl RunEnd {
    fn terminal(self) -> JobTerminal {
        match self {
            RunEnd::Completed => JobTerminal::Completed,
            RunEnd::Cancelled => JobTerminal::Cancelled,
            RunEnd::Failed => JobTerminal::Failed,
        }
    }

    fn label(self) -> &'static str {
        match self {
            RunEnd::Completed => "completed",
            RunEnd::Cancelled => "cancelled",
            RunEnd::Failed => "failed",
        }
    }
}

/// What a run records in the metadata of its job, which the poller and the readers see.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RunState {
    #[serde(default)]
    total: u64,
    #[serde(default)]
    completed: u64,
    #[serde(default)]
    failed: u64,
    #[serde(default)]
    end: Option<RunEnd>,
    #[serde(default)]
    output_file: Option<String>,
    #[serde(default)]
    error_file: Option<String>,
}

impl RunState {
    fn of(metadata: &Value) -> Option<RunState> {
        serde_json::from_value(metadata.get(RUN_KEY)?.clone()).ok()
    }

    fn counts(&self) -> RequestCounts {
        RequestCounts {
            total: self.total,
            completed: self.completed,
            failed: self.failed,
            extra: Extra::new(),
        }
    }

    fn status(&self, label: &str) -> batches::Batch {
        let file = |id: &Option<String>| id.clone().map_or(Nullable::Absent, Nullable::Value);
        batches::Batch {
            id: String::new(),
            status: label.to_owned(),
            object: None,
            endpoint: None,
            input_file_id: None,
            completion_window: None,
            output_file_id: file(&self.output_file),
            error_file_id: file(&self.error_file),
            request_counts: Some(self.counts()),
            extra: Extra::new(),
        }
    }
}

/// The counts a run recorded, for the batch object of a finished job.
pub(crate) fn recorded_counts(metadata: &Value) -> Option<RequestCounts> {
    RunState::of(metadata).map(|run| run.counts())
}

/// The poller's side of a gateway-executed batch. There is no provider to ask: the run writes its
/// progress and its end into the job's metadata, and a poll reads them back.
#[derive(Debug, Default)]
pub struct ExecutedBatchEndpoint;

impl JobEndpoint for ExecutedBatchEndpoint {
    type Create = ();
    type Status = batches::Batch;
    const KIND: JobKind = JobKind::GatewayBatch;
    const PREFIX: &'static str = "batch";

    fn submit<'a>(
        &'a self,
        _: &'a JobTarget<'a>,
        _: &'a (),
    ) -> BoxFuture<'a, Result<ProviderJobRef, UpstreamError>> {
        Box::pin(std::future::ready(Ok(ProviderJobRef::new("gateway"))))
    }

    fn poll<'a>(
        &'a self,
        target: &'a JobTarget<'a>,
        _: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<JobPoll<batches::Batch>, UpstreamError>> {
        Box::pin(std::future::ready(Ok(
            match RunState::of(target.metadata) {
                Some(run) => match run.end {
                    Some(end) => JobPoll::Terminal(run.status(end.label()), end.terminal()),
                    None => JobPoll::Running(run.status("in_progress")),
                },
                None => JobPoll::Running(RunState::default().status("in_progress")),
            },
        )))
    }

    fn cancel<'a>(
        &'a self,
        _: &'a JobTarget<'a>,
        _: &'a ProviderJobRef,
    ) -> BoxFuture<'a, Result<CancelAck, UpstreamError>> {
        Box::pin(std::future::ready(Ok(CancelAck::Accepted)))
    }

    fn finalize<'a>(
        &'a self,
        _: &'a JobTarget<'a>,
        _: &'a ProviderJobRef,
        status: &'a batches::Batch,
        _: JobTerminal,
    ) -> BoxFuture<'a, Result<Finalized, UpstreamError>> {
        let derived = status
            .output_file_id
            .value()
            .map(|id| file_spec(id, OUTPUT_ROLE))
            .into_iter()
            .chain(
                status
                    .error_file_id
                    .value()
                    .map(|id| file_spec(id, ERROR_ROLE)),
            )
            .collect();
        Box::pin(std::future::ready(Ok(Finalized {
            usage: Usage::default(),
            basis: SettlementBasis::ProvenZero,
            evidence: Some(json!({ "executor": "gateway" })),
            derived,
            charge: None,
        })))
    }

    fn label(status: &batches::Batch) -> String {
        status.status.clone()
    }
}

/// One request of the input file, as the file wrote it.
struct InputLine {
    number: u32,
    custom_id: String,
    body: Value,
}

/// A batch to run on the gateway.
pub struct ExecutedCreate<'a> {
    pub principal: &'a Arc<Principal>,
    pub request_id: RequestId,
    /// The model group of `deployment`, which the caller may use.
    pub group: ModelGroupId,
    /// The deployment that holds the input file and stores the results.
    pub deployment: &'a DeploymentRow,
    pub endpoint: BatchEndpoint,
    /// The gateway id of the input file.
    pub input_file: &'a str,
    /// The metadata the client sent with the batch.
    pub metadata: Option<Value>,
}

/// What a runner is made of.
pub struct ExecutedBatchParts {
    pub ports: LinePorts,
    pub admission: Arc<dyn CallAdmission>,
    pub jobs: Arc<AsyncJobService>,
    pub endpoint: Arc<ExecutedBatchEndpoint>,
    pub input: Arc<dyn BatchInput>,
    pub output: Arc<dyn BatchOutput>,
    pub repo: Arc<dyn AsyncJobRepo>,
    pub resources: Arc<dyn ResourceRepo>,
    pub snapshot: SnapshotHandle,
    pub clock: Arc<dyn Clock>,
}

pub struct ExecutedBatchRunner {
    parts: ExecutedBatchParts,
    tasks: TaskTracker,
    cfg: ExecutedBatchConfig,
}

fn invalid(reason: impl Into<String>) -> AppError {
    AppError::InvalidRequest {
        reason: reason.into(),
    }
}

fn bound_refusal(error: BoundError) -> AppError {
    invalid(error.to_string())
}

fn key_of(request_id: RequestId, number: u32) -> OperationKey {
    OperationKey {
        request_id,
        attempt_index: 0,
        part_index: number,
        slot: Slot::PRIMARY,
    }
}

/// The ranges of `facts` that are admitted together: runs of lines of one model group and one set
/// of end-user identities, at most `shard` lines each. A plan has one served group and one end
/// user, so the model check and the end-user budgets of every line are those of its own.
fn cut(facts: &[LineFacts], shard: usize) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for (index, line) in facts.iter().enumerate() {
        let joins = ranges.last().is_some_and(|last| {
            last.len() < shard
                && facts.get(last.start).is_some_and(|head| {
                    head.group == line.group && head.identities == line.identities
                })
        });
        match ranges.last_mut() {
            Some(last) if joins => last.end = index + 1,
            _ => ranges.push(index..index + 1),
        }
    }
    ranges
}

fn plan_of(request_id: RequestId, facts: &[LineFacts], range: &Range<usize>) -> Option<CallPlan> {
    let lines = facts.get(range.clone())?;
    let head = lines.first()?;
    let ops = (range.start..range.end)
        .zip(lines)
        .map(|(index, line)| {
            Some(PlannedOp {
                key: key_of(request_id, u32::try_from(index + 1).ok()?),
                role: OperationRole::Primary,
                parent: None,
                origin: UsageOrigin::User,
                resource: ResourceRef::ModelGroup(line.group),
                contract: SettlementContract::Metered,
                charge: ChargePolicy::Billable,
                bound: line.bound.clone(),
                priced_at: line.priced_at,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(CallPlan {
        captured_model: None,
        served_group: head.group,
        deployment: None,
        provider: None,
        tags: Vec::new(),
        requested_class: None,
        end_user: head.identities.clone(),
        input: InputTokens {
            uncached: lines.iter().map(|l| l.input).fold(0, u64::saturating_add),
            cache_read: 0,
        },
        max_output: lines
            .iter()
            .map(|l| l.max_output)
            .fold(0, u64::saturating_add),
        unboundable: lines.iter().find_map(|l| l.unboundable),
        n: 1,
        ops,
        admit_effects: Vec::new(),
    })
}

/// What happened to one line.
enum Fate {
    Pending,
    Answered(LineResult),
    Unrun,
}

struct Record {
    number: u32,
    custom_id: String,
    fate: Fate,
}

struct Shard {
    ticket: Option<Ticket>,
    items: Vec<SettleItem>,
    tokens: u64,
    pending: usize,
}

struct Work {
    slot: usize,
    shard: usize,
    line: Box<dyn FrozenLine>,
    op: LineOp,
}

struct Ended {
    slot: usize,
    shard: usize,
    fate: Fate,
    item: Option<SettleItem>,
    tokens: u64,
}

/// A batch that is admitted and has a job, ready to run.
struct Run {
    job: ManagedId,
    request_id: RequestId,
    deployment: DeploymentRow,
    records: Vec<Record>,
    shards: Vec<Shard>,
    works: Vec<Work>,
}

fn answered_failure(message: &str) -> Fate {
    Fate::Answered(LineResult::Failed {
        status: 503,
        body: json!({ "error": { "message": message, "type": "gateway_error" } }),
    })
}

impl ExecutedBatchRunner {
    pub fn new(parts: ExecutedBatchParts, cfg: ExecutedBatchConfig) -> ExecutedBatchRunner {
        ExecutedBatchRunner {
            parts,
            tasks: TaskTracker::new(),
            cfg,
        }
    }

    /// The runs in flight: close and wait on it to drain them at shutdown.
    pub fn tasks(&self) -> &TaskTracker {
        &self.tasks
    }

    /// The poller side of the batches this runner starts.
    pub fn endpoint(&self) -> Arc<ExecutedBatchEndpoint> {
        Arc::clone(&self.parts.endpoint)
    }

    /// Whether `deployment` can hold the input file's results.
    pub fn serves(&self, deployment: &DeploymentRow) -> bool {
        self.parts.output.serves(deployment)
    }

    /// Creates a batch and starts its run. Nothing is left reserved when this fails.
    pub async fn create(self: &Arc<Self>, c: ExecutedCreate<'_>) -> Result<AsyncJobRow, AppError> {
        self.parts
            .admission
            .gate(c.principal, AdmissionShape::CALL)
            .await
            .map_err(AppError::Admission)?;
        let lines = self
            .read_lines(c.input_file, c.principal, c.endpoint)
            .await?;
        let custom_ids: Vec<(u32, String)> = lines
            .iter()
            .map(|line| (line.number, line.custom_id.clone()))
            .collect();
        let frozen = self
            .freeze_all(c.principal, c.request_id, c.endpoint, lines)
            .await?;
        let facts: Vec<LineFacts> = frozen.iter().map(|line| line.facts().clone()).collect();
        let ranges = cut(&facts, self.cfg.shard.get());
        let tokens = facts.iter().fold(0u64, |sum, line| {
            sum.saturating_add(line.input)
                .saturating_add(line.max_output)
        });
        let tickets = self
            .admit_shards(c.principal, c.request_id, &facts, &ranges)
            .await?;
        let job = match self.create_job(&c, facts.len(), tokens).await {
            Ok(job) => job,
            Err(error) => {
                self.release(tickets).await;
                return Err(error);
            }
        };
        let run = self
            .start(&c, job.job.clone(), custom_ids, frozen, ranges, tickets)
            .await;
        self.tasks.spawn(Arc::clone(self).execute(run));
        Ok(job)
    }

    /// The requests of the input file, each checked on its own: one JSON object with no repeated
    /// key, a custom id no other line has, and the endpoint of the batch.
    async fn read_lines(
        &self,
        file: &str,
        principal: &Principal,
        endpoint: BatchEndpoint,
    ) -> Result<Vec<InputLine>, AppError> {
        let mut content = self.parts.input.content(file, principal).await?;
        let mut buffer: Vec<u8> = Vec::new();
        let mut lines: Vec<InputLine> = Vec::new();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut read: u64 = 0;
        while let Some(chunk) = content.next().await {
            let chunk = chunk?;
            read = read.saturating_add(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
            if read > self.cfg.max_input_bytes {
                return Err(invalid(
                    "the input file is too large for the gateway to run",
                ));
            }
            buffer.extend_from_slice(&chunk);
            while let Some(end) = buffer.iter().position(|byte| *byte == b'\n') {
                let raw: Vec<u8> = buffer.drain(..=end).collect();
                self.push_line(&mut lines, &mut seen, &raw, endpoint)?;
            }
            if buffer.len() > self.cfg.max_line_bytes {
                return Err(invalid("a line of the input file is too long"));
            }
        }
        self.push_line(&mut lines, &mut seen, &buffer, endpoint)?;
        if lines.is_empty() {
            return Err(invalid("the batch file has no requests"));
        }
        Ok(lines)
    }

    fn push_line(
        &self,
        lines: &mut Vec<InputLine>,
        seen: &mut BTreeSet<String>,
        raw: &[u8],
        endpoint: BatchEndpoint,
    ) -> Result<(), AppError> {
        let raw = raw.strip_suffix(b"\n").unwrap_or(raw);
        let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
        if raw.iter().all(u8::is_ascii_whitespace) {
            return Ok(());
        }
        let number = u32::try_from(lines.len() + 1).map_err(|_| invalid("too many lines"))?;
        if u64::from(number) > MAX_BATCH_LINES {
            return Err(invalid(format!(
                "the file has more than {MAX_BATCH_LINES} lines"
            )));
        }
        crate::inference::unique_keys(raw)
            .map_err(|reason| invalid(format!("line {number}: {reason}")))?;
        let line = BatchLine::parse(raw).map_err(|error| {
            invalid(format!(
                "line {number}: {}",
                bound_refusal(error).client_message()
            ))
        })?;
        if line.endpoint != endpoint {
            return Err(invalid(format!(
                "line {number}: the request is for another endpoint than the batch"
            )));
        }
        if !seen.insert(line.custom_id.clone()) {
            return Err(invalid(format!("line {number}: custom_id is used twice")));
        }
        lines.push(InputLine {
            number,
            custom_id: line.custom_id,
            body: line.body,
        });
        Ok(())
    }

    /// Freezes every line as the caller's call. A model the caller may not use and one that does
    /// not exist are the same refusal.
    async fn freeze_all(
        &self,
        principal: &Arc<Principal>,
        request_id: RequestId,
        endpoint: BatchEndpoint,
        lines: Vec<InputLine>,
    ) -> Result<Vec<Box<dyn FrozenLine>>, AppError> {
        let port = self
            .parts
            .ports
            .of(endpoint)
            .ok_or_else(|| invalid("the gateway does not run batches of this endpoint"))?;
        let mut frozen: Vec<Box<dyn FrozenLine>> = Vec::with_capacity(lines.len());
        let mut stream = stream::iter(lines)
            .map(|line| async move {
                let number = line.number;
                let result = port
                    .freeze_batch_line(Arc::clone(principal), request_id, line.body)
                    .await;
                (number, result)
            })
            .buffered(self.cfg.freeze_concurrency.get());
        while let Some((number, result)) = stream.next().await {
            match result {
                Ok(line) => frozen.push(line),
                Err(AppError::ModelNotFound | AppError::ModelUnavailable { .. }) => {
                    return Err(AppError::Auth(AuthError::Forbidden));
                }
                Err(AppError::InvalidRequest { reason }) => {
                    return Err(invalid(format!("line {number}: {reason}")));
                }
                Err(error) => return Err(error),
            }
        }
        Ok(frozen)
    }

    /// Admits the shards in order. The first refusal abandons the shards before it.
    async fn admit_shards(
        &self,
        principal: &Principal,
        request_id: RequestId,
        facts: &[LineFacts],
        ranges: &[Range<usize>],
    ) -> Result<Vec<Ticket>, AppError> {
        let mut tickets: Vec<Ticket> = Vec::with_capacity(ranges.len());
        for range in ranges {
            let plan = plan_of(request_id, facts, range)
                .ok_or(AppError::Internal("a shard has no lines"))?;
            match self
                .parts
                .admission
                .admit(principal, AdmissionShape::BATCH_LINES, plan)
                .await
            {
                Ok(ticket) => tickets.push(ticket),
                Err(error) => {
                    self.release(tickets).await;
                    return Err(AppError::Admission(error));
                }
            }
        }
        Ok(tickets)
    }

    async fn release(&self, tickets: Vec<Ticket>) {
        for ticket in tickets {
            self.parts.admission.abandon(ticket).await;
        }
    }

    /// The job: a zero-cost operation that holds the queued-token reservation of the whole
    /// batch and is settled by the poller when the run has ended.
    async fn create_job(
        &self,
        c: &ExecutedCreate<'_>,
        lines: usize,
        tokens: u64,
    ) -> Result<AsyncJobRow, AppError> {
        let version = price_version(&self.parts.snapshot.load())?;
        let metadata = json!({
            "input_file_id": c.input_file,
            "endpoint": c.endpoint.url(),
            "completion_window": "24h",
            "metadata": c.metadata,
            "executor": "gateway",
            "price_tier_fallback": 0,
            RUN_KEY: RunState {
                total: u64::try_from(lines).unwrap_or(u64::MAX),
                ..RunState::default()
            },
        });
        let admission = JobAdmission {
            bound: zero_bound(version),
            // A zero bound prices nothing; the operation records the instant it was opened.
            priced_at: self.parts.clock.now(),
            unboundable: None,
            input: InputTokens {
                uncached: 0,
                cache_read: 0,
            },
            max_output: 0,
            tags: Vec::new(),
            requested_class: None,
            end_user: RequestIdentities {
                header: None,
                body_user: None,
                anthropic_user_id: None,
                safety_identifier: None,
            },
            completion_window: ONE_DAY,
            metadata,
            effects: reserve_enqueued(&c.principal.facts, tokens)
                .into_iter()
                .collect(),
            child_of: None,
        };
        self.parts
            .jobs
            .create(
                &*self.parts.endpoint,
                JobCreate {
                    principal: c.principal,
                    request_id: c.request_id,
                    group: c.group,
                    deployment: c.deployment,
                    req: &(),
                    admission,
                },
            )
            .await
    }

    /// Dispatches the shards, so their leases are renewed from here on, and lays the lines out for
    /// the run. A shard that cannot be dispatched is given up and its lines fail.
    async fn start(
        &self,
        c: &ExecutedCreate<'_>,
        job: ManagedId,
        custom_ids: Vec<(u32, String)>,
        frozen: Vec<Box<dyn FrozenLine>>,
        ranges: Vec<Range<usize>>,
        tickets: Vec<Ticket>,
    ) -> Run {
        let mut records: Vec<Record> = custom_ids
            .into_iter()
            .map(|(number, custom_id)| Record {
                number,
                custom_id,
                fate: Fate::Pending,
            })
            .collect();
        let mut lines: Vec<Option<Box<dyn FrozenLine>>> = frozen.into_iter().map(Some).collect();
        let mut shards: Vec<Shard> = Vec::with_capacity(ranges.len());
        let mut works: Vec<Work> = Vec::with_capacity(records.len());
        for (shard, (range, mut ticket)) in ranges.into_iter().zip(tickets).enumerate() {
            let keys: Vec<OperationKey> = range
                .clone()
                .filter_map(|index| u32::try_from(index + 1).ok())
                .map(|number| key_of(c.request_id, number))
                .collect();
            let dispatched = self.parts.admission.dispatch(&mut ticket, &keys).await;
            if let Err(error) = dispatched {
                tracing::error!(event = "batch_shard_not_dispatched", job = %job, %error);
                self.parts.admission.abandon(ticket).await;
                for index in range {
                    if let Some(record) = records.get_mut(index) {
                        record.fate = answered_failure("the gateway could not start this request");
                    }
                }
                shards.push(Shard {
                    ticket: None,
                    items: Vec::new(),
                    tokens: 0,
                    pending: 0,
                });
                continue;
            }
            let pending = range.len();
            for index in range {
                let line = lines.get_mut(index).and_then(Option::take);
                let op = u32::try_from(index + 1).ok().and_then(|number| {
                    let key = key_of(c.request_id, number);
                    ticket
                        .operations()
                        .iter()
                        .find(|admitted| admitted.key == key)
                        .map(|admitted| LineOp {
                            id: admitted.id,
                            key,
                            event_at: admitted.event_at,
                        })
                });
                if let (Some(line), Some(op)) = (line, op) {
                    works.push(Work {
                        slot: index,
                        shard,
                        line,
                        op,
                    });
                }
            }
            shards.push(Shard {
                ticket: Some(ticket),
                items: Vec::new(),
                tokens: 0,
                pending,
            });
        }
        Run {
            job,
            request_id: c.request_id,
            deployment: c.deployment.clone(),
            records,
            shards,
            works,
        }
    }

    /// Watches the job for a cancel (or a suspension by its deadline) and cancels `token`.
    async fn watch(
        self: Arc<Self>,
        job: ManagedId,
        token: CancellationToken,
        stop: CancellationToken,
    ) {
        loop {
            tokio::select! {
                () = stop.cancelled() => return,
                () = tokio::time::sleep(self.cfg.cancel_poll) => {}
            }
            match self.parts.repo.get(&job).await {
                Ok(Some(row)) => {
                    let live = matches!(
                        row.state,
                        litellm_domain::state::async_job::AsyncJobState::Running
                            | litellm_domain::state::async_job::AsyncJobState::Cancelling
                    );
                    if row.cancel_requested_at.is_some() || !live {
                        token.cancel();
                        return;
                    }
                }
                Ok(None) => {
                    token.cancel();
                    return;
                }
                Err(error) => {
                    tracing::warn!(event = "batch_cancel_watch_failed", job = %job, %error);
                }
            }
        }
    }

    async fn execute(self: Arc<Self>, run: Run) {
        let Run {
            job,
            request_id,
            deployment,
            mut records,
            mut shards,
            works,
        } = run;
        let cancel = CancellationToken::new();
        let stop = CancellationToken::new();
        self.tasks
            .spawn(Arc::clone(&self).watch(job.clone(), cancel.clone(), stop.clone()));
        let mut ended = stream::iter(works)
            .map(|work| {
                let cancel = cancel.clone();
                async move { Self::run_line(work, &cancel).await }
            })
            .buffered(self.cfg.concurrency.get());
        while let Some(done) = ended.next().await {
            let Some(record) = records.get_mut(done.slot) else {
                continue;
            };
            record.fate = done.fate;
            let Some(shard) = shards.get_mut(done.shard) else {
                continue;
            };
            shard.items.extend(done.item);
            shard.tokens = shard.tokens.saturating_add(done.tokens);
            shard.pending = shard.pending.saturating_sub(1);
            if shard.pending == 0 {
                self.settle_shard(shard).await;
                self.record(&job, &records, None, None, None).await;
            }
        }
        drop(ended);
        stop.cancel();
        let end = self
            .finish(
                &job,
                request_id,
                &deployment,
                &records,
                cancel.is_cancelled(),
            )
            .await;
        tracing::info!(event = "batch_run_ended", job = %job, end = end.label());
    }

    async fn run_line(work: Work, cancel: &CancellationToken) -> Ended {
        let Work {
            slot,
            shard,
            line,
            op,
        } = work;
        if cancel.is_cancelled() {
            return match line.give_up(op) {
                Ok(item) => Ended {
                    slot,
                    shard,
                    fate: Fate::Unrun,
                    item: Some(item),
                    tokens: 0,
                },
                Err(error) => Self::lost(slot, shard, &error),
            };
        }
        match line.run(op).await {
            Ok(end) => Ended {
                slot,
                shard,
                fate: Fate::Answered(end.result),
                item: Some(end.item),
                tokens: end.tokens,
            },
            Err(error) => Self::lost(slot, shard, &error),
        }
    }

    /// A line whose settlement item could not be built stays dispatched, so lease recovery makes
    /// it uncertain: nothing proves what the upstream did.
    fn lost(slot: usize, shard: usize, error: &AppError) -> Ended {
        tracing::error!(event = "batch_line_unsettled", %error);
        Ended {
            slot,
            shard,
            fate: answered_failure("the gateway could not settle this request"),
            item: None,
            tokens: 0,
        }
    }

    async fn settle_shard(&self, shard: &mut Shard) {
        let Some(ticket) = shard.ticket.take() else {
            return;
        };
        let items = std::mem::take(&mut shard.items);
        if let Err(error) = settle_with_retries(
            &*self.parts.admission,
            self.cfg.settle_retries,
            ticket,
            items,
            shard.tokens,
        )
        .await
        {
            tracing::error!(event = "batch_shard_settlement_failed", %error);
        }
    }

    fn counts(records: &[Record]) -> (u64, u64) {
        records
            .iter()
            .fold((0, 0), |(completed, failed), record| match &record.fate {
                Fate::Answered(LineResult::Response { .. }) => (completed + 1, failed),
                Fate::Answered(LineResult::Failed { .. }) => (completed, failed + 1),
                Fate::Pending | Fate::Unrun => (completed, failed),
            })
    }

    /// Writes the run's progress, and its end when it has one, into the job's metadata. The
    /// write is versioned, so it is read again and retried when something else wrote first.
    async fn record(
        &self,
        job: &ManagedId,
        records: &[Record],
        end: Option<RunEnd>,
        output: Option<String>,
        error: Option<String>,
    ) -> bool {
        let (completed, failed) = Self::counts(records);
        for _ in 0..PATCH_ATTEMPTS {
            let row = match self.parts.resources.get(job).await {
                Ok(Some(row)) => row,
                Ok(None) => return false,
                Err(read) => {
                    tracing::error!(event = "batch_progress_unreadable", job = %job, error = %read);
                    return false;
                }
            };
            let mut metadata = row.metadata.clone();
            let state = RunState {
                total: u64::try_from(records.len()).unwrap_or(u64::MAX),
                completed,
                failed,
                end,
                output_file: output.clone(),
                error_file: error.clone(),
            };
            let Value::Object(map) = &mut metadata else {
                return false;
            };
            map.insert(
                RUN_KEY.to_owned(),
                serde_json::to_value(&state).unwrap_or(Value::Null),
            );
            let patch = MetadataPatch {
                metadata: Some(metadata),
                expires_at: None,
            };
            match self.parts.resources.patch(job, row.version, &patch).await {
                Ok(true) => return true,
                Ok(false) => {}
                Err(write) => {
                    tracing::error!(event = "batch_progress_unwritable", job = %job, error = %write);
                    return false;
                }
            }
        }
        tracing::error!(event = "batch_progress_conflict", job = %job);
        false
    }

    /// Stores the results, records the end of the run and makes the job due, so that the poller
    /// settles it.
    async fn finish(
        &self,
        job: &ManagedId,
        request_id: RequestId,
        deployment: &DeploymentRow,
        records: &[Record],
        cancelled: bool,
    ) -> RunEnd {
        let (output, errors) = render(request_id, records);
        let stored_output = self.store(deployment, OUTPUT_NAME, output).await;
        let stored_errors = self.store(deployment, ERROR_NAME, errors).await;
        let end = if cancelled {
            RunEnd::Cancelled
        } else if stored_output.is_err() || stored_errors.is_err() {
            RunEnd::Failed
        } else {
            RunEnd::Completed
        };
        let recorded = self
            .record(
                job,
                records,
                Some(end),
                stored_output.ok().flatten(),
                stored_errors.ok().flatten(),
            )
            .await;
        if recorded && let Err(error) = self.parts.repo.wake(job).await {
            tracing::warn!(event = "batch_wake_failed", job = %job, %error);
        }
        end
    }

    async fn store(
        &self,
        deployment: &DeploymentRow,
        name: &str,
        body: Vec<u8>,
    ) -> Result<Option<String>, ()> {
        if body.is_empty() {
            return Ok(None);
        }
        match self
            .parts
            .output
            .put(deployment, name, Bytes::from(body))
            .await
        {
            Ok(reference) => Ok(Some(reference.expose().to_owned())),
            Err(error) => {
                tracing::error!(event = "batch_results_not_stored", deployment = %deployment.id,
                    class = ?error.class, status = ?error.status);
                Err(())
            }
        }
    }
}

fn message_of(body: &Value) -> String {
    body.pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("the request failed")
        .to_owned()
}

/// The two result files, in the order of the input file: every line that was called is in the
/// output file with its answer, and the ones that failed are in the error file as well.
fn render(request_id: RequestId, records: &[Record]) -> (Vec<u8>, Vec<u8>) {
    let mut output: Vec<u8> = Vec::new();
    let mut errors: Vec<u8> = Vec::new();
    for record in records {
        let id = format!("batch_req_{request_id}_{}", record.number);
        let (status, body, failed) = match &record.fate {
            Fate::Answered(LineResult::Response { body }) => (200, body, false),
            Fate::Answered(LineResult::Failed { status, body }) => (*status, body, true),
            Fate::Pending | Fate::Unrun => continue,
        };
        let line = json!({
            "id": id,
            "custom_id": record.custom_id,
            "response": {
                "status_code": status,
                "request_id": format!("{request_id}-{}", record.number),
                "body": body,
            },
            "error": Value::Null,
        });
        push_line(&mut output, &line);
        if failed {
            let error = json!({
                "id": id,
                "custom_id": record.custom_id,
                "response": Value::Null,
                "error": { "code": "request_failed", "message": message_of(body) },
            });
            push_line(&mut errors, &error);
        }
    }
    (output, errors)
}

fn push_line(out: &mut Vec<u8>, line: &Value) {
    out.extend_from_slice(line.to_string().as_bytes());
    out.push(b'\n');
}
