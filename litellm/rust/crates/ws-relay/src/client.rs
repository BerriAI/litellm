//! The client side of a text relay after the host has accepted the WebSocket upgrade.

use futures_util::{
    SinkExt, StreamExt,
    stream::{SplitSink, SplitStream},
};
use tokio::{
    io::{AsyncRead, AsyncWrite},
    sync::Mutex,
};
use tokio_tungstenite::{
    WebSocketStream,
    tungstenite::{Error, Message, protocol::CloseFrame},
};

use crate::{ClientSocket, Close};

/// A pending read must leave the writer available for provider frames and gate denials.
pub struct WebSocketClient<S> {
    reader: Mutex<SplitStream<WebSocketStream<S>>>,
    writer: Mutex<Option<SplitSink<WebSocketStream<S>, Message>>>,
}

impl<S: AsyncRead + AsyncWrite + Unpin> WebSocketClient<S> {
    pub fn new(socket: WebSocketStream<S>) -> Self {
        let (writer, reader) = socket.split();
        Self {
            reader: Mutex::new(reader),
            writer: Mutex::new(Some(writer)),
        }
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin + Send> ClientSocket for WebSocketClient<S> {
    type Error = Error;

    async fn recv(&self) -> Result<Option<String>, Error> {
        let mut reader = self.reader.lock().await;
        while let Some(message) = reader.next().await {
            match message? {
                Message::Text(text) => return Ok(Some(text)),
                Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => continue,
                Message::Close(_) => {
                    // Tungstenite queued the peer's close reply on read.
                    if let Some(mut writer) = self.writer.lock().await.take() {
                        writer.flush().await?;
                    }
                    return Ok(None);
                }
                Message::Binary(_) => {
                    self.close(Close {
                        code: 1003,
                        reason: "Expected a text frame".to_owned(),
                    })
                    .await?;
                    return Ok(None);
                }
            }
        }
        Ok(None)
    }

    async fn send(&self, frame: String) -> Result<(), Error> {
        let mut writer = self.writer.lock().await;
        writer
            .as_mut()
            .ok_or(Error::AlreadyClosed)?
            .send(Message::Text(frame))
            .await
    }

    async fn close(&self, close: Close) -> Result<(), Error> {
        let Some(mut writer) = self.writer.lock().await.take() else {
            return Ok(());
        };
        writer
            .send(Message::Close(Some(CloseFrame {
                code: close.code.into(),
                reason: close.reason.into(),
            })))
            .await
    }
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};
    use tokio::io::{DuplexStream, duplex};
    use tokio_tungstenite::tungstenite::protocol::{Role, frame::coding::CloseCode};

    use super::*;

    #[fixture]
    async fn pair() -> (WebSocketClient<DuplexStream>, WebSocketStream<DuplexStream>) {
        let (server, peer) = duplex(4096);
        let server = WebSocketStream::from_raw_socket(server, Role::Server, None).await;
        let peer = WebSocketStream::from_raw_socket(peer, Role::Client, None).await;
        (WebSocketClient::new(server), peer)
    }

    #[rstest]
    #[tokio::test]
    async fn control_frames_stay_on_the_client_socket(
        #[future(awt)] pair: (WebSocketClient<DuplexStream>, WebSocketStream<DuplexStream>),
    ) {
        let (client, mut peer) = pair;
        peer.send(Message::Ping(vec![42])).await.unwrap();
        peer.send(Message::Pong(vec![3])).await.unwrap();
        peer.send(Message::Text("  hello  ".into())).await.unwrap();
        assert_eq!(client.recv().await.unwrap().as_deref(), Some("  hello  "));
        assert_eq!(peer.next().await.unwrap().unwrap(), Message::Pong(vec![42]));
    }

    #[rstest]
    #[case::peer_close(Message::Close(None), None)]
    #[case::binary(Message::Binary(vec![0, 1]), Some(CloseCode::Unsupported))]
    #[tokio::test]
    async fn closing_stops_writes_and_never_forwards_a_non_text_frame(
        #[future(awt)] pair: (WebSocketClient<DuplexStream>, WebSocketStream<DuplexStream>),
        #[case] incoming: Message,
        #[case] expected: Option<CloseCode>,
    ) {
        let (client, mut peer) = pair;
        peer.send(incoming).await.unwrap();
        assert_eq!(client.recv().await.unwrap(), None);
        let Message::Close(reply) = peer.next().await.unwrap().unwrap() else {
            panic!("expected a close frame");
        };
        assert_eq!(reply.map(|close| close.code), expected);
        client
            .close(Close {
                code: 1000,
                reason: String::new(),
            })
            .await
            .unwrap();
        assert!(matches!(
            client.send("late".to_owned()).await,
            Err(Error::AlreadyClosed)
        ));
    }
}
