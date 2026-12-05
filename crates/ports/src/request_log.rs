//! The request log ports (design §8.26): the non-blocking sink the request path writes to, the
//! policy source, and the query side the management API reads.

use std::future::Future;

use jiff::Timestamp;
use litellm_domain::admin::VisibleScope;
use litellm_domain::ids::{OrgId, TeamId};
use litellm_domain::request_log::{RequestLogRecord, RetentionPolicy};
use rust_decimal::Decimal;

use crate::jobs::{JobError, LeaderLease};
use crate::tenancy::AuditEntry;

/// What is kept of a request's content, redacted and cut to the policy's size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodyPayload {
    pub team_id: TeamId,
    pub request: Vec<u8>,
    pub response: Vec<u8>,
    /// Only when the policy keeps the redacted upstream request.
    pub upstream_request: Option<Vec<u8>>,
    pub truncated: bool,
    /// Hits per redaction rule group, for the audit of what was removed.
    pub redactions: serde_json::Value,
}

/// Why a record was dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DropReason {
    QueueFull,
    WriteFailed,
    Shutdown,
}

impl DropReason {
    /// Every reason; the label values of `litellm_request_log_dropped_total`.
    pub const ALL: [DropReason; 3] = [
        DropReason::QueueFull,
        DropReason::WriteFailed,
        DropReason::Shutdown,
    ];

    /// The `reason` label of `litellm_request_log_dropped_total`.
    pub fn name(self) -> &'static str {
        match self {
            DropReason::QueueFull => "queue_full",
            DropReason::WriteFailed => "write_failed",
            DropReason::Shutdown => "shutdown",
        }
    }
}

pub trait RequestLogMetrics: Send + Sync {
    fn dropped(&self, reason: DropReason, records: u64);
    fn written(&self, rows: u64);
    fn queue_depth(&self, depth: usize);

    /// A streamed response body was not kept because it outgrew the policy's bound.
    fn stream_body_over_bound(&self) {}
}

/// The request path's side of the log: never waits, never fails the request.
pub trait RequestLogSink: Send + Sync {
    fn try_record(&self, record: RequestLogRecord, body: Option<BodyPayload>);

    /// A streamed response body was not kept because it outgrew the policy's bound.
    fn stream_body_over_bound(&self) {}
}

/// The effective policy of a team: the platform's, tightened by its organization's and its own.
pub trait RequestLogPolicySource: Send + Sync {
    fn resolve(&self, org: OrgId, team: TeamId) -> RetentionPolicy;

    /// The platform policy, for requests that have no organization (failed authentication).
    fn platform(&self) -> RetentionPolicy;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RequestLogError {
    #[error("the query ran past its time limit")]
    Timeout,
    #[error("request log storage failed: {0}")]
    Storage(String),
    #[error("the sealed body cannot be opened")]
    Unreadable,
    #[error("the idempotency key was used for a different erasure")]
    IdempotencyMismatch,
}

/// The filters of a list; every field narrows. Ids are carried as the UUIDs the columns hold.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LogFilter {
    pub org_id: Option<ulid::Ulid>,
    pub team_id: Option<ulid::Ulid>,
    pub project_id: Option<ulid::Ulid>,
    pub key_id: Option<ulid::Ulid>,
    pub user_id: Option<ulid::Ulid>,
    pub end_user_id: Option<ulid::Ulid>,
    pub agent_id: Option<ulid::Ulid>,
    pub model_group_id: Option<ulid::Ulid>,
    pub deployment_id: Option<ulid::Ulid>,
    pub provider: Option<String>,
    pub route_family: Option<String>,
    pub outcome: Option<String>,
    pub http_status: Option<i16>,
    pub session_id: Option<String>,
    pub tag: Option<String>,
    pub guardrail_id: Option<ulid::Ulid>,
    pub mcp_server_id: Option<ulid::Ulid>,
    pub tool: Option<String>,
    pub min_duration_ms: Option<i32>,
    pub request_id_prefix: Option<String>,
    pub trace_id: Option<String>,
}

/// The keyset position of a list: the last row of the previous page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogCursor {
    pub started_at: Timestamp,
    pub request_id: String,
}

/// One row of a list or the metadata of one request. No body.
#[derive(Debug, Clone, PartialEq)]
pub struct LogRow {
    pub request_id: String,
    pub started_at: Timestamp,
    pub duration_ms: Option<i32>,
    pub ttft_ms: Option<i32>,
    pub surface: String,
    pub route_family: String,
    pub http_status: Option<i16>,
    pub outcome: String,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub upstream_status: Option<i16>,
    pub key_id: Option<ulid::Ulid>,
    pub key_prefix: Option<String>,
    pub org_id: Option<ulid::Ulid>,
    pub team_id: Option<ulid::Ulid>,
    pub project_id: Option<ulid::Ulid>,
    pub user_id: Option<ulid::Ulid>,
    pub end_user_id: Option<ulid::Ulid>,
    pub agent_id: Option<ulid::Ulid>,
    pub session_id: Option<String>,
    pub tags: Vec<String>,
    pub requested_model: Option<String>,
    pub served_group_id: Option<ulid::Ulid>,
    pub deployment_id: Option<ulid::Ulid>,
    pub provider: Option<String>,
    pub attempts: Option<i16>,
    pub fallback_used: Option<bool>,
    pub cache_hit: Option<bool>,
    pub stream: Option<bool>,
    pub usage_summary: Option<serde_json::Value>,
    pub cost_display: Option<Decimal>,
    pub trace_id: Option<String>,
    pub mcp_server_id: Option<ulid::Ulid>,
    pub tool_name: Option<String>,
    pub guardrail_summary: Option<serde_json::Value>,
    pub body_stored: bool,
    pub sample_weight: i32,
}

/// A billing operation or a spend event of the same request, as the detail shows it.
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerLine {
    pub kind: &'static str,
    pub id: ulid::Ulid,
    pub state: String,
    pub cost: Option<Decimal>,
}

/// The sealed body as stored; the application layer opens it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedBody {
    pub team_id: TeamId,
    pub started_at: Timestamp,
    pub request: Option<Vec<u8>>,
    pub response: Option<Vec<u8>>,
    pub upstream_request: Option<Vec<u8>>,
    pub truncated: bool,
}

/// Who an erasure is for: one user or one end user, never both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErasureSubject {
    User(ulid::Ulid),
    EndUser(ulid::Ulid),
}

pub trait RequestLogQuery: Send + Sync {
    /// The rows of `[from, to)` the scope may see, newest first, after `cursor`; `limit` rows.
    /// The scope is a predicate of the SQL, never applied afterwards.
    fn list(
        &self,
        scope: &VisibleScope,
        from: Timestamp,
        to: Timestamp,
        filter: &LogFilter,
        cursor: Option<&LogCursor>,
        limit: u32,
    ) -> impl Future<Output = Result<Vec<LogRow>, RequestLogError>> + Send;

    /// One request the scope may see, found within a day of `around` (from its ULID).
    fn get(
        &self,
        scope: &VisibleScope,
        request_id: &str,
        around: Timestamp,
    ) -> impl Future<Output = Result<Option<(LogRow, Vec<LedgerLine>)>, RequestLogError>> + Send;

    /// The sealed body of a request the scope may see; `None` when expired or never stored.
    fn body(
        &self,
        scope: &VisibleScope,
        request_id: &str,
        around: Timestamp,
    ) -> impl Future<Output = Result<Option<SealedBody>, RequestLogError>> + Send;

    /// Creates the erasure request; an organization-scoped actor passes its organization so the
    /// executor touches only that organization's rows.
    /// Records the request and its audit entry in one transaction. `id` is derived from the
    /// caller and its idempotency key: `true` when the request was created, `false` when the
    /// same request had already been made under that key; the key reused for another subject or
    /// organization is `IdempotencyMismatch`.
    fn create_erasure(
        &self,
        audit: &AuditEntry,
        id: ulid::Ulid,
        org: Option<OrgId>,
        subject: ErasureSubject,
    ) -> impl Future<Output = Result<bool, RequestLogError>> + Send;

    /// Writes the audit row of a body read: who read which request, never the content.
    fn audit_body_read(
        &self,
        audit: &AuditEntry,
        request_id: &str,
        org: Option<OrgId>,
        team: Option<TeamId>,
    ) -> impl Future<Output = Result<(), RequestLogError>> + Send;

    /// Whether `subject` belongs to `org` (a user by membership, an end user by its row).
    fn subject_in_org(
        &self,
        org: OrgId,
        subject: ErasureSubject,
    ) -> impl Future<Output = Result<bool, RequestLogError>> + Send;
}

/// The stored `request-logging` rows: the platform's, each organization's and each team's.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PolicyRows {
    pub platform: Option<RetentionPolicy>,
    pub orgs: Vec<(OrgId, RetentionPolicy)>,
    pub teams: Vec<(TeamId, RetentionPolicy)>,
}

/// Reads every `request-logging` row; the policy source refreshes from it.
pub trait RequestLogPolicyRepo: Send + Sync {
    fn load(&self) -> impl Future<Output = Result<PolicyRows, RequestLogError>> + Send;
}

/// One record with the body that goes with it.
#[derive(Debug)]
pub struct Queued {
    pub record: RequestLogRecord,
    pub body: Option<BodyPayload>,
}

/// The writer's end of the queue.
pub trait RecordSource: Send {
    /// The next record; `None` once every producer is gone and nothing is left.
    fn recv(&mut self) -> futures_util::future::BoxFuture<'_, Option<Queued>>;

    /// A record that is already queued, without waiting.
    fn try_recv(&mut self) -> Option<Queued>;

    /// Records waiting.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A window of whole UTC days, `from` included and `to` excluded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DayWindow {
    pub from: jiff::civil::Date,
    pub to: jiff::civil::Date,
}

/// How `/analytics/requests` groups each day.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestGrouping {
    None,
    RouteFamily,
    Status,
}

impl RequestGrouping {
    pub fn column(self) -> &'static str {
        match self {
            RequestGrouping::None => "",
            RequestGrouping::RouteFamily => "route_family",
            RequestGrouping::Status => "status",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DailyCount {
    pub day: String,
    pub group: String,
    pub requests: i64,
    pub errors: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct StatusCount {
    pub http_status: Option<i16>,
    pub requests: i64,
}

/// One entry of a top list; `id` is `None` for the bucket of requests without that dimension
/// (failed authentications have no tenant).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct TopEntry {
    pub id: Option<ulid::Ulid>,
    pub requests: i64,
    pub errors: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ErrorReport {
    pub daily: Vec<DailyCount>,
    pub by_status: Vec<StatusCount>,
    pub top_keys: Vec<TopEntry>,
    pub top_teams: Vec<TopEntry>,
    pub top_users: Vec<TopEntry>,
    pub top_groups: Vec<TopEntry>,
    pub top_deployments: Vec<TopEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CacheRate {
    pub model_group_id: Option<ulid::Ulid>,
    pub requests: i64,
    pub cache_hits: i64,
}

/// Counts from `request_rollups` joined with money and tokens from `spend_rollups`: the money is
/// the ledger's, never the request log's.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Insight {
    pub period: String,
    pub model_group_id: Option<ulid::Ulid>,
    pub provider: Option<String>,
    pub requests: i64,
    pub successful_requests: i64,
    pub failed_requests: i64,
    pub spend: Decimal,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ClientActivity {
    pub client_kind: String,
    pub dau: i64,
    pub wau: i64,
    pub mau: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ClientUser {
    pub client_kind: String,
    pub user_id: ulid::Ulid,
    pub requests: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ToolStat {
    pub mcp_server_id: Option<ulid::Ulid>,
    pub tool_name: Option<String>,
    pub calls: i64,
    pub errors: i64,
    pub duration_ms_sum: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct GuardrailStat {
    pub guardrail_id: ulid::Ulid,
    pub decision: String,
    pub count: i64,
    pub duration_ms_sum: i64,
}

/// A key that wrote the prompt cache and never read it back in the window.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct LeakyKey {
    pub key_id: ulid::Ulid,
    pub cache_write_tokens: i64,
    pub requests: i64,
}

/// One tag's day of use, all from the ledger's rollups: requests, tokens and spend.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TagActivity {
    pub day: String,
    pub tag_id: ulid::Ulid,
    pub tag_name: String,
    pub requests: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub spend: Decimal,
}

/// One day of prompt-cache traffic: the metered input tokens by how the cache treated them. Detail
/// rows are sampled on success, so every sum is weighted by `sample_weight`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DailyCacheTokens {
    pub day: String,
    pub requests: i64,
    pub input_uncached_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
}

/// One page of a ranked report: `offset` rows skipped, at most `limit` rows taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Paging {
    pub limit: u32,
    pub offset: u32,
}

/// A ranked page and how many rows the whole ranking holds.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Ranked<T> {
    pub items: Vec<T>,
    pub total: i64,
}

/// The owner a key breakdown narrows to, inside the caller's visible scope. `EndUser` (the legacy
/// `customer` and `end_user` views) ranks the keys that served one end user by that end user's
/// spend only, read from the ledger's `spend_events`: the rollups carry no key x end user cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyOwner {
    Any,
    Org(ulid::Ulid),
    Team(ulid::Ulid),
    User(ulid::Ulid),
    EndUser(ulid::Ulid),
    /// The keys whose calls were billed to one agent (`spend_events.agent_billing_id`, §8.23.7): the
    /// calls of its own agent keys, and the calls made to it by a key that acts as no agent. Ranked
    /// by that attributed spend only, read from the ledger's `spend_events` like `EndUser`: the
    /// rollups carry no key x agent cut.
    Agent(ulid::Ulid),
}

/// What `/analytics/keys` ranks: the keys of an owner, optionally only their spend on one model
/// group, optionally only keys whose name or prefix matches `search`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyBreakdown {
    pub owner: KeyOwner,
    pub model_group: Option<ulid::Ulid>,
    pub search: Option<String>,
    pub page: Paging,
}

/// One key's use over a window, from the ledger's `key` rollups.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct KeySpend {
    pub key_id: ulid::Ulid,
    pub name: Option<String>,
    pub key_prefix: Option<String>,
    pub team_id: ulid::Ulid,
    pub owner_user_id: Option<ulid::Ulid>,
    pub requests: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub spend: Decimal,
}

/// The owner a user breakdown narrows to, inside the caller's visible scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserOwner {
    Any,
    Org(ulid::Ulid),
    Team(ulid::Ulid),
}

/// One user's use over a window: the sum of the ledger's `membership` rollups of the memberships
/// the caller may see.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct UserSpend {
    pub user_id: ulid::Ulid,
    pub requests: i64,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub spend: Decimal,
}

/// Which requester column `/analytics/requesters` lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequesterKind {
    User,
    EndUser,
}

/// A user or end user that made requests in the window. `label` is the user's email or the end
/// user's external id; `search` matches it, case-insensitively, anywhere in it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Requester {
    pub id: ulid::Ulid,
    pub label: Option<String>,
    pub requests: i64,
}

/// What `/analytics/deployments` reads: the deployments of one model group, optionally only the
/// requests of one key or one end user, and the slow-request count above `slow_ms`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeploymentQuery {
    pub model_group: ulid::Ulid,
    pub key: Option<ulid::Ulid>,
    pub end_user: Option<ulid::Ulid>,
    pub slow_ms: Option<u32>,
}

/// One day of one deployment of the group, from `request_rollups`: the latency sums let a reader
/// derive the mean latency, the latency per output token and the mean time to first token.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DeploymentDay {
    pub day: String,
    pub deployment_id: Option<ulid::Ulid>,
    pub provider: Option<String>,
    pub requests: i64,
    pub errors: i64,
    pub duration_ms_sum: i64,
    pub ttft_ms_sum: i64,
    pub ttft_count: i64,
    pub output_tokens: i64,
}

/// The failed requests of one deployment with one HTTP status.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DeploymentErrors {
    pub deployment_id: Option<ulid::Ulid>,
    pub http_status: Option<i16>,
    pub errors: i64,
}

/// The requests of one deployment, and how many of them took `slow_ms` or longer. Detail rows are
/// sampled on success, so both counts are weighted by `sample_weight`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SlowCount {
    pub deployment_id: Option<ulid::Ulid>,
    pub requests: i64,
    pub slow: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DeploymentReport {
    pub daily: Vec<DeploymentDay>,
    pub errors_by_status: Vec<DeploymentErrors>,
    /// Empty unless the query asked for `slow_ms`.
    pub slow: Vec<SlowCount>,
}

pub trait AnalyticsQuery: Send + Sync {
    fn requests(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        grouping: RequestGrouping,
    ) -> impl Future<Output = Result<Vec<DailyCount>, RequestLogError>> + Send;

    fn errors(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> impl Future<Output = Result<ErrorReport, RequestLogError>> + Send;

    fn cache(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> impl Future<Output = Result<Vec<CacheRate>, RequestLogError>> + Send;

    fn model_insights(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        weekly: bool,
    ) -> impl Future<Output = Result<Vec<Insight>, RequestLogError>> + Send;

    fn user_agents(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> impl Future<Output = Result<(Vec<ClientActivity>, Vec<ClientUser>), RequestLogError>> + Send;

    fn tools(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> impl Future<Output = Result<Vec<ToolStat>, RequestLogError>> + Send;

    fn guardrails(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        guardrail: Option<ulid::Ulid>,
    ) -> impl Future<Output = Result<Vec<GuardrailStat>, RequestLogError>> + Send;

    /// Keys whose prompt cache writes in the window are above zero with no cache read at all.
    fn leaky_keys(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> impl Future<Output = Result<Vec<LeakyKey>, RequestLogError>> + Send;

    /// Per UTC day and tag, the use the ledger rolled up. Tags belong to an organization, so only
    /// the platform and organization scopes see any.
    fn tag_activity(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> impl Future<Output = Result<Vec<TagActivity>, RequestLogError>> + Send;

    /// Per UTC day, the cache read, cache write and uncached input tokens of the window.
    fn prompt_caching(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
    ) -> impl Future<Output = Result<Vec<DailyCacheTokens>, RequestLogError>> + Send;

    /// The visible keys ranked by their spend in the window, highest first.
    fn key_spend(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        q: &KeyBreakdown,
    ) -> impl Future<Output = Result<Ranked<KeySpend>, RequestLogError>> + Send;

    /// The users of the visible memberships ranked by their spend in the window, highest first.
    fn user_spend(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        owner: UserOwner,
        page: Paging,
    ) -> impl Future<Output = Result<Ranked<UserSpend>, RequestLogError>> + Send;

    /// The users or end users of the visible request rollups, most requests first.
    fn requesters(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        kind: RequesterKind,
        search: Option<&str>,
        page: Paging,
    ) -> impl Future<Output = Result<Ranked<Requester>, RequestLogError>> + Send;

    /// Per day and deployment of one model group, the visible request counts and latency sums.
    fn deployments(
        &self,
        scope: &VisibleScope,
        w: DayWindow,
        q: DeploymentQuery,
    ) -> impl Future<Output = Result<DeploymentReport, RequestLogError>> + Send;
}

/// An erasure request that still has work to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErasureWork {
    pub id: ulid::Ulid,
    pub requested_by: String,
    pub org: Option<OrgId>,
    pub subject: ErasureSubject,
}

/// What one batch of an erasure did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErasureStep {
    pub rows: u64,
    pub bodies: u64,
}

/// The deletes of the request log jobs. Every write is one transaction that starts with the
/// lease's fence, so a deposed leader cannot delete anything.
pub trait RequestLogMaintenance: Send + Sync {
    /// Organizations whose log retention is shorter than `platform_default_days`, with their days.
    fn short_retention_orgs(
        &self,
        platform_default_days: u32,
    ) -> impl Future<Output = Result<Vec<(OrgId, u32)>, JobError>> + Send;

    /// Deletes up to `batch` detail rows of `org` that started before `cutoff` (bodies of those
    /// rows go with them); returns how many.
    fn delete_org_details(
        &self,
        lease: &LeaderLease,
        org: OrgId,
        cutoff: Timestamp,
        batch: u32,
    ) -> impl Future<Output = Result<u64, JobError>> + Send;

    /// Teams whose body retention is set (`teams.body_retention_days`), with their days.
    fn team_body_retention(
        &self,
    ) -> impl Future<Output = Result<Vec<(TeamId, u32)>, JobError>> + Send;

    /// Deletes up to `batch` stored bodies of `team` that started before `cutoff`, leaving the
    /// detail rows (`body_stored` becomes false); returns how many.
    fn delete_team_bodies(
        &self,
        lease: &LeaderLease,
        team: TeamId,
        cutoff: Timestamp,
        batch: u32,
    ) -> impl Future<Output = Result<u64, JobError>> + Send;

    /// Erasure requests that are `pending` or `running`, oldest first.
    fn open_erasures(&self) -> impl Future<Output = Result<Vec<ErasureWork>, JobError>> + Send;

    /// Runs one batch of `work`: nulls the identifiers of up to `batch` rows of its subject and
    /// deletes their bodies; the request becomes `running`.
    fn erase_batch(
        &self,
        lease: &LeaderLease,
        work: &ErasureWork,
        batch: u32,
    ) -> impl Future<Output = Result<ErasureStep, JobError>> + Send;

    /// Marks the request `done` with its totals and audits it.
    fn finish_erasure(
        &self,
        lease: &LeaderLease,
        work: &ErasureWork,
        audit: &AuditEntry,
    ) -> impl Future<Output = Result<(), JobError>> + Send;
}

/// The route family the request log recorded for a request (`chat`, `messages`, `responses`,
/// `embeddings`, `completions`, `gemini`, ...). It is the recorded protocol of a call, which a
/// reader of the call's logged body must prefer to any guess from the body's shape.
pub trait RequestRoutes: Send + Sync {
    /// `None` when the log has no row for the request (it is sampled, or already purged).
    fn route_family<'a>(
        &'a self,
        request: litellm_domain::ids::RequestId,
    ) -> futures_util::future::BoxFuture<'a, Result<Option<String>, RequestLogError>>;
}
