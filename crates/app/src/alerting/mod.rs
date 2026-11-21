//! Alert delivery (design §8.22): the router that reads alerts from the event log and the sender
//! that delivers them to channels.

mod channels;
mod env;
mod invitation;
mod router;

pub use channels::{
    CHANNEL_UNAVAILABLE, CIRCUIT_OPEN, ChannelEnv, ChannelResources, ChannelSender, DELIVERED,
    FAILED, NO_DRIVER, RATE_LIMITED, RetryPolicy,
};
pub use env::EgressChannelEnv;
pub use invitation::{EmailInvitationDelivery, INVITATION_EVENT};
pub use router::{AlertRouter, DEFAULT_BUCKET, ROUTER_NAME};
