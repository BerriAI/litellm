//! Alert channel, email and alert storage ports (§8.22.3).

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::alerting::{AlertRoute, AlertType, BudgetScope, Level, Silence};
use litellm_domain::ids::{ApiKeyId, ChannelId, CredentialId, OrgId};
use litellm_domain::integrations::DeliveryError;
use litellm_util::secret::SecretValue;

use crate::egress::Egress;
use crate::integration::RepoError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ChannelKind {
    Slack,
    Teams,
    Webhook,
    Smtp,
    SendGrid,
    Resend,
    PagerDuty,
}

impl ChannelKind {
    pub fn resolve(name: &str) -> Option<ChannelKind> {
        [
            ChannelKind::Slack,
            ChannelKind::Teams,
            ChannelKind::Webhook,
            ChannelKind::Smtp,
            ChannelKind::SendGrid,
            ChannelKind::Resend,
            ChannelKind::PagerDuty,
        ]
        .into_iter()
        .find(|kind| kind.name() == name)
    }

    pub fn name(&self) -> &'static str {
        match self {
            ChannelKind::Slack => "slack",
            ChannelKind::Teams => "teams",
            ChannelKind::Webhook => "webhook",
            ChannelKind::Smtp => "smtp",
            ChannelKind::SendGrid => "sendgrid",
            ChannelKind::Resend => "resend",
            ChannelKind::PagerDuty => "pagerduty",
        }
    }
}

pub struct ChannelCx<'a> {
    pub channel: ChannelId,
    pub config: &'a serde_json::Value,
    pub secrets: &'a BTreeMap<String, SecretValue>,
    pub egress: &'a dyn Egress,
    pub now: Timestamp,
}

/// An alert after template rendering. `count` is above 1 for a digest or a merged batch;
/// `resolved` closes a PagerDuty incident.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedAlert {
    pub alert_type: AlertType,
    pub level: Level,
    pub title: String,
    pub body: String,
    pub dedup_key: String,
    pub count: u32,
    pub resolved: bool,
    /// The budget account of a `budget_alerts` alert; it picks the recipients of a mail.
    pub budget_scope: Option<BudgetScope>,
    /// The key of a key lifecycle alert; its owner is the one recipient of the key mail.
    pub key: Option<ApiKeyId>,
}

pub trait AlertChannel: Send + Sync {
    fn kind(&self) -> ChannelKind;

    fn send<'a>(
        &'a self,
        cx: &'a ChannelCx<'a>,
        msg: &'a RenderedAlert,
    ) -> BoxFuture<'a, Result<(), DeliveryError>>;
}

/// `Debug` omits the body: mail bodies carry invitation links and budget figures.
#[derive(Clone, PartialEq, Eq)]
pub struct Mail {
    pub to: Vec<String>,
    pub subject: String,
    pub body: String,
}

impl fmt::Debug for Mail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Mail")
            .field("to", &self.to)
            .field("subject", &self.subject)
            .field("body", &"")
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EmailError {
    #[error("email delivery failed, retry later")]
    Retryable,
    #[error("email rejected")]
    Permanent,
    #[error("email transport not configured")]
    NotConfigured,
}

pub trait EmailSender: Send + Sync {
    fn send<'a>(&'a self, mail: Mail) -> BoxFuture<'a, Result<(), EmailError>>;
}

/// Who an event mail goes to: the addresses configured for a budget account, and the owner of a key.
pub trait RecipientRepo: Send + Sync {
    /// At most `limit` addresses, in a stable order.
    fn recipients<'a>(
        &'a self,
        scope: &'a BudgetScope,
        limit: usize,
    ) -> BoxFuture<'a, Result<Vec<String>, RepoError>>;

    /// The address of the active user who owns `key`; `None` for a key of a service account, a key
    /// without an owner and an owner who is not active.
    fn key_owner(&self, key: ApiKeyId) -> BoxFuture<'_, Result<Option<String>, RepoError>>;
}

/// Whether an event mail is switched on (`email_event_settings`); `org` `None` asks for the
/// platform default.
pub trait EmailEventSettings: Send + Sync {
    fn enabled<'a>(
        &'a self,
        org: Option<OrgId>,
        event: &'a str,
    ) -> BoxFuture<'a, Result<bool, RepoError>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlertStateRow {
    pub first_sent_at: Timestamp,
    pub last_sent_at: Timestamp,
    pub count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlertDelivery {
    pub channel: ChannelId,
    pub alert_type: AlertType,
    pub dedup_key: String,
    /// How the attempt ended (`delivered`, `failed`, `circuit_open`, `rate_limited`, ...). It never
    /// holds a message body.
    pub result: &'static str,
    pub template: Option<String>,
    /// SHA-256 of the recipient of a mail, never the address.
    pub recipient_sha256: Option<String>,
    pub at: Timestamp,
}

/// A channel as stored: its kind, owner and configuration. Secrets are not part of it.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelRow {
    pub id: ChannelId,
    pub kind: ChannelKind,
    pub owner_org: Option<OrgId>,
    pub config: serde_json::Value,
    pub credential: Option<CredentialId>,
    pub active: bool,
}

pub trait AlertRepo: Send + Sync {
    fn routes(&self) -> BoxFuture<'_, Result<Vec<AlertRoute>, RepoError>>;

    fn silences(&self, now: Timestamp) -> BoxFuture<'_, Result<Vec<Silence>, RepoError>>;

    /// Records an occurrence of `(alert_type, dedup_key)` and returns the state after it. An
    /// occurrence more than `window` after the first one opens a new window: count 1 again.
    fn touch_state<'a>(
        &'a self,
        alert_type: AlertType,
        dedup_key: &'a str,
        now: Timestamp,
        window: Duration,
    ) -> BoxFuture<'a, Result<AlertStateRow, RepoError>>;

    fn channel(&self, id: ChannelId) -> BoxFuture<'_, Result<Option<ChannelRow>, RepoError>>;

    fn record_delivery<'a>(
        &'a self,
        delivery: &'a AlertDelivery,
    ) -> BoxFuture<'a, Result<(), RepoError>>;
}

/// An operational alert the delivery machinery raises about itself (`ops_*` types).
#[derive(Debug, Clone, PartialEq)]
pub struct OpsAlert {
    pub alert_type: AlertType,
    pub level: Level,
    pub org: Option<OrgId>,
    pub summary: String,
    pub detail: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AlertWriteError {
    #[error("database error: {0}")]
    Db(String),
}

/// Writes one `event_outbox` row of kind `ops` in a short transaction.
pub trait OpsAlertWriter: Send + Sync {
    fn emit<'a>(&'a self, a: &'a OpsAlert) -> BoxFuture<'a, Result<(), AlertWriteError>>;
}

/// SHA-256 of a mail address, trimmed and lowercased: the delivery log keeps this in place of
/// the address.
pub fn address_sha256(address: &str) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(address.trim().to_lowercase().as_bytes()))
}

/// The platform-level channels of the license-free kinds (Slack, Teams, webhook, SMTP) that an
/// alert aimed at an unlicensed channel is delivered to instead.
pub trait CoreChannelRepo: Send + Sync {
    /// Active platform channels with an enabled global route reaching down to `level`; every
    /// active platform core channel when no route qualifies.
    fn core_channels(&self, level: Level) -> BoxFuture<'_, Result<Vec<ChannelId>, RepoError>>;
}

pub trait EmailEventSettingsStore: EmailEventSettings {
    fn set<'a>(
        &'a self,
        org: Option<OrgId>,
        event: &'a str,
        enabled: bool,
        template: Option<&'a str>,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    /// Removes the overrides of `org` (`None` for the platform defaults).
    fn reset(&self, org: Option<OrgId>) -> BoxFuture<'_, Result<(), RepoError>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowKind {
    /// Upstream errors of one deployment (408 and 5xx), one cell per minute.
    Err5xx,
    /// Attempts of one deployment that took longer than the slow threshold.
    Slow,
    /// Upstream errors of one `provider:region`.
    RegionErr,
}

/// What one minute of one window counted: events, the largest value seen and the first sample.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct WindowCell {
    pub count: u64,
    pub max: u64,
    pub first: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum WindowError {
    #[error("alert window store unavailable")]
    Unavailable,
    #[error("stored alert window is corrupt")]
    Corrupt,
}

/// The per-minute counters the data plane feeds and the detectors read (design §8.22.1). A
/// minute is `unix_seconds / 60`.
pub trait AlertWindows: Send + Sync {
    fn incr<'a>(
        &'a self,
        kind: WindowKind,
        subject: &'a str,
        minute: i64,
        count: u64,
        max: u64,
        sample: Option<&'a str>,
    ) -> BoxFuture<'a, Result<(), WindowError>>;

    /// The cells of the minutes `from..=to` that hold anything, oldest first.
    fn read<'a>(
        &'a self,
        kind: WindowKind,
        subject: &'a str,
        from: i64,
        to: i64,
    ) -> BoxFuture<'a, Result<Vec<(i64, WindowCell)>, WindowError>>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HangingOperation {
    pub operation: litellm_domain::ids::OperationId,
    pub org: OrgId,
    pub deployment: Option<litellm_domain::ids::DeploymentId>,
    pub request_id: String,
    pub dispatched_at: Timestamp,
}

/// Operations dispatched before a cutoff that have not finished (design §8.22.2
/// `llm_requests_hanging`): PostgreSQL is the truth about what is in flight.
pub trait HangingRepo: Send + Sync {
    fn hanging(
        &self,
        cutoff: Timestamp,
        limit: usize,
    ) -> BoxFuture<'_, Result<Vec<HangingOperation>, RepoError>>;
}

/// What one user spent on `day` and in the month containing it, and the daily average of the
/// days before `day`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserSpend {
    pub user: litellm_domain::ids::UserId,
    pub org: OrgId,
    pub day: rust_decimal::Decimal,
    pub month: rust_decimal::Decimal,
    pub baseline_daily: rust_decimal::Decimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankBy {
    Team,
    Key,
    ModelGroup,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpendRank {
    pub id: String,
    pub cost: rust_decimal::Decimal,
}

/// One deployment's requests of a UTC day from `request_rollups`: what `daily_reports` ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeploymentDay {
    pub deployment: litellm_domain::ids::DeploymentId,
    pub requests: u64,
    pub errors: u64,
    pub duration_ms_sum: u64,
    pub output_tokens: u64,
}

/// Requests that left their requested model group, per requested and served group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FallbackStat {
    pub requested: litellm_domain::ids::ModelGroupId,
    pub served: litellm_domain::ids::ModelGroupId,
    pub requests: u64,
}

/// A budget account with a hard limit and what its period has spent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectedAccount {
    pub scope_kind: String,
    pub scope_id: String,
    pub period_type: String,
    pub period_start: jiff::civil::Date,
    pub org: Option<OrgId>,
    pub settled: rust_decimal::Decimal,
    pub hard_limit: rust_decimal::Decimal,
}

/// What the spend and report detectors read (design §8.22.2): reads only, over `spend_events`,
/// `spend_rollups`, `budget_accounts` and the partition catalog.
pub trait SpendAlertSource: Send + Sync {
    fn user_spend(
        &self,
        day: jiff::civil::Date,
        baseline_days: u32,
    ) -> BoxFuture<'_, Result<Vec<UserSpend>, RepoError>>;

    fn top_spend(
        &self,
        from: jiff::civil::Date,
        to: jiff::civil::Date,
        by: RankBy,
        limit: usize,
    ) -> BoxFuture<'_, Result<Vec<SpendRank>, RepoError>>;

    fn fallbacks(
        &self,
        day: jiff::civil::Date,
    ) -> BoxFuture<'_, Result<Vec<FallbackStat>, RepoError>>;

    /// The per-deployment totals of `day` from `request_rollups`; only deployments with requests.
    fn deployment_days(
        &self,
        day: jiff::civil::Date,
    ) -> BoxFuture<'_, Result<Vec<DeploymentDay>, RepoError>>;

    fn price_missing_since(&self, since: Timestamp) -> BoxFuture<'_, Result<u64, RepoError>>;

    fn default_partition_rows(&self) -> BoxFuture<'_, Result<u64, RepoError>>;

    fn accounts_with_hard_limit(
        &self,
        today: jiff::civil::Date,
    ) -> BoxFuture<'_, Result<Vec<ProjectedAccount>, RepoError>>;

    /// Spend of the organization-team rollups of `provider` on `day`.
    fn captured(
        &self,
        day: jiff::civil::Date,
        provider: &str,
    ) -> BoxFuture<'_, Result<rust_decimal::Decimal, RepoError>>;

    fn record_capture<'a>(
        &'a self,
        day: jiff::civil::Date,
        provider: &'a str,
        captured: rust_decimal::Decimal,
        billed: rust_decimal::Decimal,
        ratio: Option<rust_decimal::Decimal>,
    ) -> BoxFuture<'a, Result<(), RepoError>>;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BillingSourceError {
    #[error("the billing source is unavailable")]
    Unavailable,
    #[error("the billing source answered something unreadable")]
    Unreadable,
}

/// The provider's own bill for a UTC day, in the currency the gateway prices in.
pub trait BillingSource: Send + Sync {
    fn billed(
        &self,
        day: jiff::civil::Date,
    ) -> BoxFuture<'_, Result<rust_decimal::Decimal, BillingSourceError>>;
}

/// How a PostgreSQL transaction failed (design §8.22.4): the class `db_exceptions` aggregates by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DbFailureClass {
    Connection,
    Timeout,
    Serialization,
}

impl DbFailureClass {
    pub fn name(self) -> &'static str {
        match self {
            DbFailureClass::Connection => "connection",
            DbFailureClass::Timeout => "timeout",
            DbFailureClass::Serialization => "serialization",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ClaimError {
    #[error("claim store unavailable")]
    Unavailable,
}

/// One claim per `(error class, window)` across instances: the first caller gets `true`, so one
/// instance sends the `db_exceptions` alert of a window (design §8.22.4).
pub trait SidecarClaims: Send + Sync {
    fn claim<'a>(
        &'a self,
        class: &'a str,
        window: i64,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<bool, ClaimError>>;
}

/// A `db_exceptions` alert the sidecar sent while PostgreSQL could not take it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarAlert {
    pub instance: String,
    pub class: DbFailureClass,
    pub window: i64,
    pub operations: BTreeMap<String, u64>,
    pub message: String,
    pub sent_at: Timestamp,
}

/// Writes the alerts the sidecar sent into `event_outbox` once PostgreSQL is back, marked
/// `sidecar = true`, so they reach `event_log` and `alert_state` through the one sequencer
/// (design §8.22.4). A repeated write of one alert is a no-op.
pub trait SidecarLedger: Send + Sync {
    fn record<'a>(&'a self, alert: &'a SidecarAlert) -> BoxFuture<'a, Result<(), AlertWriteError>>;
}

/// Told how each settlement transaction ended, so consecutive failures can raise
/// `failed_tracking_spend` without going through PostgreSQL (design §8.22.2, D37).
pub trait SettlementObserver: Send + Sync {
    fn succeeded(&self);

    fn failed(&self);
}

/// How far behind an internal consumer is: when the oldest event it has not consumed was
/// sequenced, or `None` when it has consumed everything (design §8.22.2 watchdog).
pub trait ConsumerLag: Send + Sync {
    fn oldest_pending<'a>(
        &'a self,
        consumer: &'a str,
    ) -> BoxFuture<'a, Result<Option<Timestamp>, RepoError>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FilterRejection {
    #[error("the filter is longer than {0} bytes")]
    TooLong(usize),
    #[error("the filter does not parse")]
    Parse,
    #[error("the filter has more than {0} nodes")]
    TooLarge(usize),
    #[error("the filter uses something outside the alert filter language")]
    Unsupported,
    #[error("the filter names a variable the alert does not have")]
    UnknownVariable,
}

/// The CEL filter of a route or a silence (design §8.22): a boolean over the alert's type,
/// level, organization and team. `passes` is false for a filter it cannot evaluate, so an alert
/// is never routed on a condition nobody checked.
pub trait AlertFilter: Send + Sync {
    fn check(&self, source: &str) -> Result<(), FilterRejection>;

    fn passes(&self, source: &str, alert: &litellm_domain::alerting::Alert) -> bool;
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoredRoute {
    pub id: ulid::Ulid,
    pub route: AlertRoute,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoredSilence {
    pub id: ulid::Ulid,
    pub silence: Silence,
    pub created_by: String,
    pub reason: Option<String>,
}

/// The management writes of channels, routes and silences (design §8.22.6). Each write stores
/// its audit record in the same transaction.
pub trait AlertAdminRepo: Send + Sync {
    fn create_channel<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        row: &'a ChannelRow,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    /// The channels `reach` covers: every channel, or those of its organizations.
    fn channels(
        &self,
        reach: &crate::platform::AdminReach,
    ) -> BoxFuture<'_, Result<Vec<ChannelRow>, RepoError>>;

    /// Removes the channel and, with it, the routes that point at it.
    fn delete_channel<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        row: &'a ChannelRow,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn create_route<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        route: &'a StoredRoute,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    /// The routes `reach` covers: every route, or those scoped to its organizations or to their
    /// teams.
    fn stored_routes(
        &self,
        reach: &crate::platform::AdminReach,
    ) -> BoxFuture<'_, Result<Vec<StoredRoute>, RepoError>>;

    fn delete_route<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        route: &'a StoredRoute,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn create_silence<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        silence: &'a StoredSilence,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    /// The silences `reach` covers: every silence, or those scoped to its organizations or their
    /// teams.
    fn stored_silences(
        &self,
        reach: &crate::platform::AdminReach,
    ) -> BoxFuture<'_, Result<Vec<StoredSilence>, RepoError>>;

    fn delete_silence<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        silence: &'a StoredSilence,
    ) -> BoxFuture<'a, Result<(), RepoError>>;
}

/// One delivery of an alert, with the state of its dedup key; no body and no recipient.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryRow {
    pub alert_type: String,
    pub dedup_key: String,
    pub channel: ChannelId,
    pub template: Option<String>,
    pub result: String,
    pub attempted_at: Timestamp,
    pub count: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DetectorSetting {
    pub detector: String,
    pub org: Option<OrgId>,
    pub settings: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmailEventRow {
    pub event: String,
    pub enabled: bool,
    pub template: Option<String>,
}

/// The rest of the alert management writes and reads (design §8.22.6): channel updates, the
/// delivery history, detector settings and the event mail settings. Every write stores its audit
/// record in the same transaction.
pub trait AlertAdminExtraRepo: Send + Sync {
    fn update_channel<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        row: &'a ChannelRow,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    /// Records that `row` was tested and how that ended; nothing else is stored.
    fn audit_channel_test<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        row: &'a ChannelRow,
        result: &'a str,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    /// The newest deliveries first, to the channels `reach` covers (every channel, or those of
    /// its organizations).
    fn history(
        &self,
        reach: &crate::platform::AdminReach,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<HistoryRow>, RepoError>>;

    /// The detector settings `reach` covers: every setting, or those of its organizations.
    fn detector_settings(
        &self,
        reach: &crate::platform::AdminReach,
    ) -> BoxFuture<'_, Result<Vec<DetectorSetting>, RepoError>>;

    fn set_detector_setting<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        setting: &'a DetectorSetting,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn email_events(
        &self,
        org: Option<OrgId>,
    ) -> BoxFuture<'_, Result<Vec<EmailEventRow>, RepoError>>;

    fn set_email_event<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        org: Option<OrgId>,
        row: &'a EmailEventRow,
    ) -> BoxFuture<'a, Result<(), RepoError>>;

    fn reset_email_events<'a>(
        &'a self,
        audit: &'a crate::tenancy::AuditEntry,
        org: Option<OrgId>,
    ) -> BoxFuture<'a, Result<(), RepoError>>;
}

/// A cursor state that needs an operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProblemState {
    Misconfigured,
    Stalled,
}

impl ProblemState {
    pub fn name(self) -> &'static str {
        match self {
            ProblemState::Misconfigured => "misconfigured",
            ProblemState::Stalled => "stalled",
        }
    }
}

/// A destination whose cursor is `misconfigured` or `stalled`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProblemCursor {
    pub integration: litellm_domain::ids::IntegrationId,
    pub org: Option<OrgId>,
    pub kind: String,
    pub state: ProblemState,
}

/// The destinations that need an operator, read from their stored cursor state.
pub trait ProblemCursors: Send + Sync {
    fn problem_cursors(&self) -> BoxFuture<'_, Result<Vec<ProblemCursor>, RepoError>>;
}

/// A leader-elected job whose last runs all failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedJob {
    pub name: String,
    pub failures: u32,
}

/// The jobs that failed `at_least` runs in a row.
pub trait FailedJobs: Send + Sync {
    fn failed_jobs(&self, at_least: u32) -> BoxFuture<'_, Result<Vec<FailedJob>, RepoError>>;
}
