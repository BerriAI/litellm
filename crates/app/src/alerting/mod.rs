//! Alert delivery (design §8.22): the router that reads alerts from the event log and the sender
//! that delivers them to channels.

mod admin;
mod capture;
mod channels;
mod detectors;
mod detectors_spend;
mod email_events;
mod env;
mod invitation;
mod ops_emitters;
mod router;
mod sidecar;

pub use admin::{
    AlertAdmin, AlertAdminError, AlertAdminParts, ChannelPatch, ChannelTester,
    InvalidReason as AlertInvalidReason, NewChannel, NewSilence, TestResult,
};
pub use capture::{CAPTURE_AT, CAPTURE_JOB, ProviderBill, SpendCaptureCheck};
pub use channels::{
    ALREADY_DELIVERED, CHANNEL_UNAVAILABLE, CIRCUIT_OPEN, ChannelEnv, ChannelResources,
    ChannelSender, DELIVERED, EMAIL_EVENT_DISABLED, EMAIL_EVENTS_UNLICENSED, FAILED, NO_DRIVER,
    RATE_LIMITED, REROUTED_UNLICENSED, RetryPolicy,
};
pub use detectors::{
    DetectorSettings, HANGING_JOB, HangingDetector, OUTAGE_JOB, OutageDetector, SLOW_JOB,
    SlowDetector,
};
pub use detectors_spend::{
    DAILY_REPORT_JOB, DEPRECATION_JOB, DailyReport, DeprecationDetector, FALLBACK_JOB,
    FallbackReport, PROJECTION_JOB, ProjectedLimitDetector, REPORTS_JOB, SpendReports,
    SpendSettings, TRACKING_JOB, TrackingDetector, USER_SPEND_JOB, UserSpendDetector,
};
pub use email_events::{
    BUDGET_ALERTS, KEY_CREATED, KEY_ROTATED, USER_INVITED, channel_feature, event_mail_feature,
    event_of, is_email,
};
pub use env::EgressChannelEnv;
pub use invitation::{EmailInvitationDelivery, INVITATION_EVENT};
pub use litellm_ports::alerting::{
    ChannelKind, ChannelRow, DetectorSetting, EmailEventRow, HistoryRow, StoredRoute, StoredSilence,
};
pub use ops_emitters::{
    EXTERNAL_WRITERS, JOB_FAILED_AFTER, JOB_FAILURE_JOB, JobFailureWatch, STATE_SWEEP_JOB,
    StateAlertSweeper, WRITTEN_HERE,
};
pub use router::{AlertRouter, DEFAULT_BUCKET, ROUTER_NAME};
pub use sidecar::{
    AlertPipelineWatchdog, AlertSidecar, DbFailure, ROUTER_STALL_AFTER, SETTLE_FAIL_ALERT_AFTER,
    SETTLE_FAIL_ALERT_EVERY, SIDECAR_QUEUE, SIDECAR_WINDOW_SECONDS, SettlementFailureCounter,
    SidecarTargets,
};
