//! Alert delivery (design §8.22): the router that reads alerts from the event log and the sender
//! that delivers them to channels.

mod capture;
mod channels;
mod detectors;
mod detectors_spend;
mod email_events;
mod env;
mod invitation;
mod router;
mod sidecar;

pub use channels::{
    ALREADY_DELIVERED, CHANNEL_UNAVAILABLE, CIRCUIT_OPEN, EMAIL_EVENT_DISABLED, REROUTED_UNLICENSED,
     ChannelEnv, ChannelResources, ChannelSender, DELIVERED,
    FAILED, NO_DRIVER, RATE_LIMITED, RetryPolicy,
};
pub use email_events::{BUDGET_ALERTS, KEY_CREATED, USER_INVITED, channel_feature, event_of, is_email};
pub use capture::{CAPTURE_AT, CAPTURE_JOB, ProviderBill, SpendCaptureCheck};
pub use detectors_spend::{
    DEPRECATION_JOB, DeprecationDetector, FALLBACK_JOB, FallbackReport, PROJECTION_JOB,
    ProjectedLimitDetector, REPORTS_JOB, SpendReports, SpendSettings, TRACKING_JOB,
    TrackingDetector, USER_SPEND_JOB, UserSpendDetector,
};
pub use detectors::{
    DetectorSettings, HANGING_JOB, HangingDetector, OUTAGE_JOB, OutageDetector, SLOW_JOB,
    SlowDetector,
};
pub use env::EgressChannelEnv;
pub use invitation::{EmailInvitationDelivery, INVITATION_EVENT};
pub use router::{AlertRouter, DEFAULT_BUCKET, ROUTER_NAME};
pub use sidecar::{
    AlertPipelineWatchdog, AlertSidecar, DbFailure, ROUTER_STALL_AFTER, SETTLE_FAIL_ALERT_AFTER,
    SETTLE_FAIL_ALERT_EVERY, SIDECAR_QUEUE, SIDECAR_WINDOW_SECONDS, SettlementFailureCounter,
    SidecarTargets,
};
