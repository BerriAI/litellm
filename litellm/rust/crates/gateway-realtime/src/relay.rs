//! Moves frames between the client's socket and the provider's, as sent.

use std::time::Duration;

use futures_util::{Sink, SinkExt, Stream, StreamExt, future::Either};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio_tungstenite::{
    WebSocketStream,
    tungstenite::{self, Message},
};

/// How long one direction has to deliver what is in flight, its close included, once the other
/// has ended.
const CLOSE_GRACE: Duration = Duration::from_secs(10);

/// Relays every frame both ways until either side closes. A close frame goes to the other side
/// with its code and reason, and a side that goes away without one closes the other.
pub(crate) async fn relay<C, U>(client: WebSocketStream<C>, upstream: WebSocketStream<U>)
where
    C: AsyncRead + AsyncWrite + Unpin,
    U: AsyncRead + AsyncWrite + Unpin,
{
    let (mut to_client, mut from_client) = client.split();
    let (mut to_upstream, mut from_upstream) = upstream.split();
    let delivered = {
        let upward = std::pin::pin!(pump(&mut from_client, &mut to_upstream));
        let downward = std::pin::pin!(pump(&mut from_upstream, &mut to_client));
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

async fn pump(
    from: &mut (impl Stream<Item = Result<Message, tungstenite::Error>> + Unpin),
    to: &mut (impl Sink<Message> + Unpin),
) {
    while let Some(Ok(message)) = from.next().await {
        let closing = message.is_close();
        if to.send(message).await.is_err() || closing {
            return;
        }
    }
    to.close().await.ok();
}
