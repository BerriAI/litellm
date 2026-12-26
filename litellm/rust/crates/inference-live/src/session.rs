//! One relayed session: how it opens, and what it reports when it ends

use std::time::Duration;

use litellm_llms::base_llm::live::LiveUpstream;
use litellm_llms_types::formats::live::{MeteredEvent, SessionStart};

/// How long the relay waits for the provider to finish once the session is ending
pub const CLOSE_DEADLINE: Duration = Duration::from_secs(5);

pub struct LiveSession {
    pub upstream: LiveUpstream,
    pub opening: Opening,
    /// How long the session's billing clock ran before the relay connected, so the wall clock bills from the start of
    /// the call rather than the handshake
    pub elapsed_before_connect: Duration,
    pub close_deadline: Duration,
}

pub enum Opening {
    /// A new session, opened with this start frame. It already names the deployment's model
    Start(SessionStart),
    /// Join a session already running upstream. Only the client that started it ends it
    Attach(Attach),
}

pub struct Attach {
    pub session_id: String,
    /// Set when this join bills the session. Holds what earlier joins already billed, which the provider's running
    /// total repeats
    pub metered: Option<Duration>,
}

/// How a relayed session ended
#[derive(Clone, Debug, PartialEq)]
pub enum LiveEnd {
    /// The provider never took the session: the gate refused its start, or the handshake or connection failed. The
    /// client has been told why
    NotConnected,
    Connected(LiveOutcome),
}

#[derive(Clone, Debug, PartialEq)]
pub struct LiveOutcome {
    /// The metered frames, in the order the provider sent them, reduced to the last word on each
    pub events: Vec<MeteredEvent>,
    /// Session time this relay bills. Zero for a join that does not meter
    pub billed: Duration,
    /// The provider dropped the session before closing it, or relaying failed
    pub ended_abnormally: bool,
}
