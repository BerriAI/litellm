//! Alert delivery (design §8.22): the router that reads alerts from the event log and the sender
//! that delivers them to channels.

mod channels;
mod detectors;
mod email_events;
mod env;
mod invitation;
mod router;

pub use channels::{
    ALREADY_DELIVERED, CHANNEL_UNAVAILABLE, CIRCUIT_OPEN, EMAIL_EVENT_DISABLED, REROUTED_UNLICENSED,
     ChannelEnv, ChannelResources, ChannelSender, DELIVERED,
    FAILED, NO_DRIVER, RATE_LIMITED, RetryPolicy,
};
pub use email_events::{BUDGET_ALERTS, KEY_CREATED, USER_INVITED, channel_feature, event_of, is_email};
pub use detectors::{
    DetectorSettings, HANGING_JOB, HangingDetector, OUTAGE_JOB, OutageDetector, SLOW_JOB,
    SlowDetector,
};
pub use env::EgressChannelEnv;
pub use invitation::{EmailInvitationDelivery, INVITATION_EVENT};
pub use router::{AlertRouter, DEFAULT_BUCKET, ROUTER_NAME};
