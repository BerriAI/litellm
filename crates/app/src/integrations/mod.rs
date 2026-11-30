//! Integration delivery pipeline (design §8.19.3).

mod admin;
mod bisect;
mod config;
mod delivery;
mod entitlement;
mod export;
mod payloads;
mod retention;
mod secret_opener;
mod sequencer;

pub(crate) use admin::canonical;
pub use admin::{
    AdminError, AdminServices, AdminStore, ConflictReason, Created, DLQ_PAGE_MAX, DeadLetterReplay,
    DeadLetterView, ExportRunError, ExportRunner, IntegrationAdmin, IntegrationPatch,
    InvalidReason, KindInfo, NewIntegration, PAGE_DEFAULT, PAGE_MAX, Page,
};
pub use bisect::{BisectOutcome, Probe, bisect};
pub use config::{
    Audience, ConfigActor, ConfigValidator, ConnectionTester, IntegrationConfigError,
    SUMMARY_BODY_LIMIT, TestSendError, TestSendServices, TestSummary, TestVerdict,
    ValidatedIntegration,
};
pub use delivery::{
    DEFAULT_SLOTS, DeliveryConfig, DeliveryServices, DeliveryWorker, IDLE_RECLAIM,
    InternalConsumer, LEASE_RENEW_EVERY, POLL_INTERVAL, ROUND_BUDGET, ReplayError, ReplayOutcome,
    ensure_internal_consumer, internal_consumer_id,
};
pub use entitlement::{DEFERRED_RECHECK, EntitlementSweeper, resume_entitled};
pub use export::{EXPORT_CHECK_EVERY, EXPORT_JOB, ExportJob, ExportServices, QueuedExportRunner};
pub use litellm_ports::integration::{
    Consent, CursorState, ExportCursor, ExportRun, IntegrationRecord, IntegrationStatus, PolicyRef,
    ScopeRef,
};
pub use litellm_ports::tenancy::Actor;
pub use payloads::{
    CallContent, ContentCapture, ContentPlan, ContentRecorder, LoggingPolicySource,
    LoggingSettings, NoContent, NoEventControls, PayloadError, PayloadStore, PolicyEventControls,
    REDACTION_VERSION, RequestEventControls, SnapshotPolicies,
};
pub use retention::{EventLogRetention, MAX_PURGE_BATCHES, PURGE_BATCH};
pub use secret_opener::{CredentialRows, IntegrationSecrets, SecretOpenError, SecretOpener};
pub use sequencer::{BATCH_LIMIT, DEPTH_REPORT_PERIOD, EMPTY_POLL, OutboxSequencer};
