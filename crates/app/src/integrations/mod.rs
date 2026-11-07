//! Integration delivery pipeline (design §8.19.3).

mod bisect;
mod config;
mod delivery;
mod entitlement;
mod payloads;
mod retention;
mod secret_opener;
mod sequencer;

pub use bisect::{BisectOutcome, Probe, bisect};
pub use config::{
    Audience, ConfigActor, ConfigSchemas, ConfigValidator, ConnectionTester,
    IntegrationConfigError, SUMMARY_BODY_LIMIT, TestSendError, TestSendServices, TestSummary,
    TestVerdict, ValidatedIntegration,
};
pub use delivery::{
    DEFAULT_SLOTS, DeliveryConfig, DeliveryServices, DeliveryWorker, IDLE_RECLAIM,
    LEASE_RENEW_EVERY, POLL_INTERVAL, ROUND_BUDGET, ReplayError, ReplayOutcome,
};
pub use entitlement::{DEFERRED_RECHECK, EntitlementSweeper, resume_entitled};
pub use payloads::{
    CallContent, ContentCapture, ContentPlan, ContentRecorder, LoggingPolicySource, NoContent,
    PayloadError, PayloadStore, REDACTION_VERSION,
};
pub use retention::{EventLogRetention, MAX_PURGE_BATCHES, PURGE_BATCH};
pub use secret_opener::{CredentialRows, IntegrationSecrets, SecretOpenError, SecretOpener};
pub use sequencer::{BATCH_LIMIT, DEPTH_REPORT_PERIOD, EMPTY_POLL, OutboxSequencer};
