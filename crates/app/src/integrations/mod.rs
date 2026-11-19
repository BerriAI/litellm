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

pub use admin::{
    AdminError, AdminServices, AdminStore, ConflictReason, Created, DLQ_PAGE_MAX, DeadLetterReplay,
    DeadLetterView, ExportRunError, ExportRunner, IntegrationAdmin, IntegrationPatch,
    InvalidReason, KindInfo, NewIntegration, PAGE_DEFAULT, PAGE_MAX, Page,
};
pub use bisect::{BisectOutcome, Probe, bisect};
pub use litellm_ports::integration::{
    Consent, CursorState, ExportCursor, ExportRun, IntegrationRecord, IntegrationStatus, PolicyRef,
    ScopeRef,
};
pub use litellm_ports::tenancy::Actor;
pub use config::{
    Audience, ConfigActor, ConfigValidator, ConnectionTester, IntegrationConfigError,
    SUMMARY_BODY_LIMIT, TestSendError, TestSendServices, TestSummary, TestVerdict,
    ValidatedIntegration,
};
pub use delivery::{
    InternalConsumer, ensure_internal_consumer, internal_consumer_id,
    DEFAULT_SLOTS, DeliveryConfig, DeliveryServices, DeliveryWorker, IDLE_RECLAIM,
    LEASE_RENEW_EVERY, POLL_INTERVAL, ROUND_BUDGET, ReplayError, ReplayOutcome,
};
pub use entitlement::{DEFERRED_RECHECK, EntitlementSweeper, resume_entitled};
pub use export::{EXPORT_CHECK_EVERY, EXPORT_JOB, ExportJob, ExportServices};
pub use payloads::{
    CallContent, ContentCapture, ContentPlan, ContentRecorder, LoggingPolicySource, NoContent,
    LoggingSettings, NoEventControls, PayloadError, PayloadStore, PolicyEventControls, REDACTION_VERSION,
    RequestEventControls, SnapshotPolicies,
};
pub use retention::{EventLogRetention, MAX_PURGE_BATCHES, PURGE_BATCH};
pub use secret_opener::{CredentialRows, IntegrationSecrets, SecretOpenError, SecretOpener};
pub use sequencer::{BATCH_LIMIT, DEPTH_REPORT_PERIOD, EMPTY_POLL, OutboxSequencer};
