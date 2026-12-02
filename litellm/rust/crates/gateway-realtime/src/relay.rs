//! Moves frames between the client's socket and the provider's, as sent.

use std::time::Duration;

use futures_util::{Sink, SinkExt, Stream, StreamExt, future::Either};
use strum::IntoStaticStr;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio_tungstenite::{
    WebSocketStream,
    tungstenite::{
        self, Message,
        error::ProtocolError,
        protocol::{CloseFrame, frame::coding::CloseCode},
    },
};

/// How long one direction has to deliver what is in flight, its close included, once the other
/// has ended.
const CLOSE_GRACE: Duration = Duration::from_secs(10);

/// Relays every frame both ways until either side closes. A close frame goes to the other side
/// with its code and reason. A side that goes away or breaks without one closes the other with a
/// code that says which: 1001 gone, 1002 protocol error, 1011 any other read failure.
pub(crate) async fn relay<C, U>(client: WebSocketStream<C>, upstream: WebSocketStream<U>)
where
    C: AsyncRead + AsyncWrite + Unpin,
    U: AsyncRead + AsyncWrite + Unpin,
{
    let (mut to_client, mut from_client) = client.split();
    let (mut to_upstream, mut from_upstream) = upstream.split();
    let delivered = {
        let upward = std::pin::pin!(pump(Side::Client, &mut from_client, &mut to_upstream));
        let downward = std::pin::pin!(pump(Side::Provider, &mut from_upstream, &mut to_client));
        match futures_util::future::select(upward, downward).await {
            Either::Left(((), downward)) => tokio::time::timeout(CLOSE_GRACE, downward).await,
            Either::Right(((), upward)) => tokio::time::timeout(CLOSE_GRACE, upward).await,
        }
    };
    // A side that closed first is still owed the answer to its close, which is only written here.
    let closed = tokio::time::timeout(CLOSE_GRACE, async {
        to_client.close().await.ok();
        to_upstream.close().await.ok();
    })
    .await;
    if delivered.is_err() || closed.is_err() {
        tracing::debug!("realtime session ended with frames undelivered");
    }
}

/// The side of a session a direction reads its frames from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, IntoStaticStr)]
enum Side {
    #[strum(serialize = "client")]
    Client,
    #[strum(serialize = "provider")]
    Provider,
}

/// Why one direction of a session stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, IntoStaticStr)]
enum DirectionEnd {
    /// A close frame was read and passed on with its code and reason.
    #[strum(serialize = "closed")]
    Closed,
    /// The side it reads went away without a close frame.
    #[strum(serialize = "gone")]
    Gone,
    /// The side it reads broke the WebSocket protocol.
    #[strum(serialize = "protocol_error")]
    ProtocolError,
    /// Reading the side failed for another reason.
    #[strum(serialize = "read_failed")]
    ReadFailed,
    /// The other side would not take a frame, so nothing more can reach it.
    #[strum(serialize = "unsent")]
    Unsent,
}

impl DirectionEnd {
    fn of(error: &tungstenite::Error) -> Self {
        match error {
            tungstenite::Error::ConnectionClosed
            | tungstenite::Error::AlreadyClosed
            | tungstenite::Error::Protocol(ProtocolError::ResetWithoutClosingHandshake) => {
                Self::Gone
            }
            tungstenite::Error::Protocol(_) => Self::ProtocolError,
            _ => Self::ReadFailed,
        }
    }

    /// The close the other side is sent when the side it reads passed none on. The reason names
    /// the relay's view, never the error, so nothing of either side reaches the other.
    fn close(self) -> Option<Message> {
        let (code, reason) = match self {
            Self::Closed | Self::Unsent => return None,
            Self::Gone => (CloseCode::Away, "the other side went away"),
            Self::ProtocolError => (CloseCode::Protocol, "the other side broke the protocol"),
            Self::ReadFailed => (CloseCode::Error, "the relay could not read the other side"),
        };
        Some(Message::Close(Some(CloseFrame {
            code,
            reason: reason.into(),
        })))
    }
}

/// Passes every frame read from `side` on to the other, in order, then tells the other side why
/// it stopped: the close it read, or a close of the relay's own whose code says what went wrong.
async fn pump(
    side: Side,
    from: &mut (impl Stream<Item = Result<Message, tungstenite::Error>> + Unpin),
    to: &mut (impl Sink<Message> + Unpin),
) {
    let end = loop {
        let message = match from.next().await {
            None => break DirectionEnd::Gone,
            Some(Err(error)) => break DirectionEnd::of(&error),
            Some(Ok(message)) => message,
        };
        let closing = message.is_close();
        if to.send(message).await.is_err() {
            break DirectionEnd::Unsent;
        }
        if closing {
            break DirectionEnd::Closed;
        }
    };
    if let Some(close) = end.close() {
        to.send(close).await.ok();
    }
    let broke = matches!(end, DirectionEnd::ProtocolError | DirectionEnd::ReadFailed);
    let (read, end) = (<&str>::from(side), <&str>::from(end));
    if side == Side::Provider && broke {
        tracing::warn!(
            side = read,
            end,
            "realtime relay stopped reading the provider"
        );
    } else {
        tracing::debug!(side = read, end, "realtime relay direction ended");
    }
}
