//! One relayed session: how it opens, and what it reports when it ends

use std::time::Duration;

use litellm_llms::base_llm::live::LiveUpstream;
use litellm_llms_types::formats::live::{MeteredEvent, SessionStart};
use litellm_ws_relay::{ClientSocket, OpenFailure};
use tokio::time::timeout;

/// How long the relay waits for the provider to finish once the session is ending
pub const CLOSE_DEADLINE: Duration = Duration::from_secs(5);
const START_TIMEOUT: Duration = Duration::from_secs(30);

/// What the host learned before it could authorize a Live model and select a deployment.
#[derive(Debug, PartialEq)]
pub enum ClientStart {
    Requested(SessionStart),
    Invalid,
    TimedOut,
    Disconnected,
}

/// Read one start frame from a new client. An attach already has a session and skips this step.
pub async fn read_start<C: ClientSocket>(client: &C) -> Result<ClientStart, C::Error> {
    let Ok(first) = timeout(START_TIMEOUT, client.recv()).await else {
        return Ok(ClientStart::TimedOut);
    };
    let Some(frame) = first? else {
        return Ok(ClientStart::Disconnected);
    };
    Ok(match SessionStart::parse(&frame) {
        Some(start) => ClientStart::Requested(start),
        None => ClientStart::Invalid,
    })
}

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
    /// The relay reported this opening failure to the client.
    NotConnected(OpenFailure),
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

#[cfg(test)]
mod tests {
    use futures_util::SinkExt;
    use litellm_ws_relay::WebSocketClient;
    use rstest::rstest;
    use tokio::io::duplex;
    use tokio_tungstenite::{
        WebSocketStream,
        tungstenite::{Message, protocol::Role},
    };

    use super::*;

    #[rstest]
    #[case::timeout(None, ClientStart::TimedOut)]
    #[case::disconnect(Some(Message::Close(None)), ClientStart::Disconnected)]
    #[case::invalid(Some(Message::Text(r#"{"type":"session.update"}"#.into())), ClientStart::Invalid)]
    #[tokio::test(start_paused = true)]
    async fn a_failed_start_tells_the_host_why_there_is_no_model(
        #[case] first: Option<Message>,
        #[case] expected: ClientStart,
    ) {
        let (server, peer) = duplex(4096);
        let client = WebSocketClient::new(
            WebSocketStream::from_raw_socket(server, Role::Server, None).await,
        );
        let mut peer = WebSocketStream::from_raw_socket(peer, Role::Client, None).await;
        let wait = if first.is_none() {
            START_TIMEOUT
        } else {
            Duration::ZERO
        };
        if let Some(message) = first {
            peer.send(message).await.unwrap();
        }
        let start = tokio::time::Instant::now();
        let outcome = read_start(&client).await.unwrap();
        assert_eq!(outcome, expected);
        assert_eq!(start.elapsed(), wait);
    }
}
