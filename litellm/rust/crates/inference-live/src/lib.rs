//! Relays a Live session between a client and the provider, and reports what it metered

mod notice;
mod protocol;
mod retention;
mod session;

pub use litellm_inference::Error;
pub use protocol::relay;
pub use session::{
    Attach, CLOSE_DEADLINE, ClientStart, LiveEnd, LiveOutcome, LiveSession, Opening, read_start,
};
