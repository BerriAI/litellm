//! Live's rules for the shared relay: a start frame or an attach, `session.close` for a client that leaves, and the
//! metered frames a session bills from

use litellm_inference::Error;
use litellm_llms::{ErrorDetail, base_llm::live::LiveUpstream};
use litellm_llms_types::formats::live::{MeteredEvent, is_session_close};
use litellm_ws_relay::{
    ClientSocket, Connect, ErrorKind, FrameGate, Observed, OpenFailure, Protocol, Provider,
    Relayed, WebSocketTarget,
};

use crate::{
    notice,
    retention::{self, Retention},
    session::{LiveEnd, LiveOutcome, LiveSession, Opening},
};

const SESSION_CLOSE: &str = r#"{"type": "session.close"}"#;

/// Relays one Live session and reports what it metered. Every failure is reported to the client before this returns
pub async fn relay<P, C, G>(provider: &P, session: LiveSession, client: &C, gate: &G) -> LiveEnd
where
    P: Provider<Target = WebSocketTarget>,
    C: ClientSocket,
    G: FrameGate,
{
    let close_deadline = session.close_deadline;
    litellm_ws_relay::relay(Live(session), provider, client, gate, close_deadline).await
}

struct Live(LiveSession);

impl Protocol for Live {
    type Target = WebSocketTarget;
    type Meter = Retention;
    type Outcome = LiveEnd;

    fn connect(&self) -> Result<Connect<WebSocketTarget>, Error> {
        let session = &self.0;
        let (upstream, start) = match &session.opening {
            Opening::Start(start) => (
                session.upstream.clone(),
                Some(serde_json::to_string(start).map_err(|error| {
                    Error::invalid_request(ErrorDetail::invalid("Live session.start", error))
                })?),
            ),
            Opening::Attach(attach) => (session.upstream.attach(&attach.session_id)?, None),
        };
        let LiveUpstream { url, headers } = upstream;
        Ok(Connect {
            target: WebSocketTarget { url, headers },
            start,
        })
    }

    fn observe(&self, retention: &mut Retention, frame: &str) -> Observed {
        let Some(event) = MeteredEvent::read(frame) else {
            return Observed::Ongoing;
        };
        let closed = matches!(event, MeteredEvent::SessionClosed { .. });
        retention.retain(event);
        if closed {
            Observed::Ended
        } else {
            Observed::Ongoing
        }
    }

    fn closes(&self, client_frame: &str) -> bool {
        is_session_close(client_frame)
    }

    /// Only the client that started a session ends it
    fn close_frame(&self) -> Option<String> {
        matches!(self.0.opening, Opening::Start(_)).then(|| SESSION_CLOSE.to_owned())
    }

    fn error_event(&self, message: &str, kind: ErrorKind) -> String {
        notice::error_event(message, kind)
    }

    fn not_connected(self, cause: OpenFailure) -> LiveEnd {
        LiveEnd::NotConnected(cause)
    }

    fn connected(self, retention: Retention, relayed: Relayed) -> LiveEnd {
        let session = self.0;
        let wall_clock = session.elapsed_before_connect + relayed.elapsed;
        let events = retention.events();
        let (billed, events) = match &session.opening {
            Opening::Start(_) => (retention::session_seconds(&events, wall_clock), events),
            Opening::Attach(attach) => match attach.metered {
                Some(already_billed) => retention::join_billing(events, already_billed, wall_clock),
                None => (std::time::Duration::ZERO, events),
            },
        };
        LiveEnd::Connected(LiveOutcome {
            events,
            billed,
            ended_abnormally: relayed.abnormal,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use litellm_llms_types::formats::live::SessionStart;
    use litellm_secret_value::SecretValue;
    use rstest::rstest;

    use super::*;
    use crate::session::Attach;

    fn live(opening: Opening) -> Live {
        Live(LiveSession {
            upstream: LiveUpstream {
                url: SecretValue::new("wss://h/v1/live/sessions".to_owned()),
                headers: Vec::new(),
            },
            opening,
            elapsed_before_connect: Duration::ZERO,
            close_deadline: Duration::ZERO,
        })
    }

    fn start() -> Opening {
        Opening::Start(
            SessionStart::parse(r#"{"type":"session.start","session":{"model":"gpt-live-1"}}"#)
                .expect("a session.start frame"),
        )
    }

    fn attach() -> Opening {
        Opening::Attach(Attach {
            session_id: "sess_1".to_owned(),
            metered: None,
        })
    }

    #[rstest]
    #[case::started(start(), Some(SESSION_CLOSE))]
    #[case::attached(attach(), None)]
    fn only_the_client_that_started_a_session_ends_it_when_it_leaves(
        #[case] opening: Opening,
        #[case] close: Option<&str>,
    ) {
        assert_eq!(live(opening).close_frame().as_deref(), close);
    }

    #[rstest]
    #[case::session_close(r#"{"type": "session.close"}"#, true)]
    #[case::other_frame(r#"{"type": "session.update"}"#, false)]
    fn a_client_ends_its_session_with_session_close(#[case] frame: &str, #[case] closes: bool) {
        assert_eq!(live(start()).closes(frame), closes);
    }
}
