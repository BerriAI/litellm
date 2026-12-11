//! The provider side of a session over a WebSocket that carries the client's frames as they are, as OpenAI and Azure
//! do for Live, Realtime, and Responses

use std::time::Duration;

use futures_util::{
    SinkExt, StreamExt,
    stream::{SplitSink, SplitStream},
};
use litellm_error::Report;
use litellm_http::{
    Client,
    websocket::{self, MessageLimit, UpstreamWebSocket},
};
use litellm_inference::Error;
use litellm_llms::ErrorDetail;
use litellm_secret_value::SecretValue;
use tokio::sync::Mutex;
use tokio_tungstenite::tungstenite::{
    Message,
    http::{HeaderMap, HeaderName, HeaderValue},
};

use crate::peer::{Close, Provider, ProviderSocket, Received};

/// Where a provider WebSocket opens: the URL and the headers that authenticate it
#[derive(Clone, Debug)]
pub struct WebSocketTarget {
    pub url: SecretValue,
    pub headers: Vec<(String, SecretValue)>,
}

pub struct WebSocketProvider<'a> {
    pub http: &'a Client,
    pub limit: MessageLimit,
    pub connect_timeout: Option<Duration>,
}

impl Provider for WebSocketProvider<'_> {
    type Target = WebSocketTarget;
    type Socket = WebSocket;

    async fn connect(&self, target: &WebSocketTarget) -> Result<WebSocket, Error> {
        let socket = websocket::connect(
            self.http,
            target.url.expose(),
            headers(target)?,
            self.connect_timeout,
            self.limit,
        )
        .await?;
        let (sink, stream) = socket.split();
        Ok(WebSocket {
            sink: Mutex::new(sink),
            stream: Mutex::new(stream),
        })
    }
}

/// One open provider WebSocket. Sending and receiving hold separate locks, so both directions run at once
pub struct WebSocket {
    sink: Mutex<SplitSink<UpstreamWebSocket, Message>>,
    stream: Mutex<SplitStream<UpstreamWebSocket>>,
}

impl ProviderSocket for WebSocket {
    async fn send(&self, frame: String) -> Result<(), Error> {
        self.sink
            .lock()
            .await
            .send(Message::Text(frame))
            .await
            .map_err(|error| litellm_http::Error::from(error).into())
    }

    async fn recv(&self) -> Result<Received, Error> {
        let mut stream = self.stream.lock().await;
        loop {
            return Ok(match stream.next().await {
                Some(Ok(Message::Text(text))) => Received::Frame(text),
                Some(Ok(Message::Binary(bytes))) => {
                    Received::Frame(String::from_utf8(bytes).map_err(|error| {
                        Error::invalid_response(ErrorDetail::invalid("WebSocket frame", error))
                    })?)
                }
                Some(Ok(Message::Close(frame))) => Received::Closed(match frame {
                    Some(frame) => Close {
                        code: frame.code.into(),
                        reason: frame.reason.into_owned(),
                    },
                    None => Close {
                        code: 1005,
                        reason: String::new(),
                    },
                }),
                Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_))) => continue,
                Some(Err(error)) => Received::Dropped(Report::new(&error).to_string()),
                None => Received::Dropped("the connection ended without a close frame".to_owned()),
            });
        }
    }

    async fn close(&self) {
        if let Err(error) = self.sink.lock().await.close().await {
            tracing::debug!(error = %Report::new(&error), "Provider WebSocket did not close cleanly");
        }
    }
}

fn headers(target: &WebSocketTarget) -> Result<HeaderMap, Error> {
    target
        .headers
        .iter()
        .map(|(name, value)| {
            let name = name.parse::<HeaderName>().map_err(|error| {
                Error::invalid_request(ErrorDetail::invalid("WebSocket header name", error))
            })?;
            let mut value = HeaderValue::from_str(value.expose()).map_err(|error| {
                Error::invalid_request(ErrorDetail::invalid("WebSocket header value", error))
            })?;
            value.set_sensitive(true);
            Ok((name, value))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::{net::SocketAddr, sync::Arc};

    use futures_util::{SinkExt, StreamExt};
    use litellm_http::{
        ClientVariant, HttpClientPool, HttpSettings, Resolution, media::PublicDnsResolver,
    };
    use rstest::rstest;
    use tokio::{net::TcpListener, sync::oneshot};
    use tokio_tungstenite::{
        WebSocketStream, accept_hdr_async,
        tungstenite::{
            Message,
            handshake::server::{ErrorResponse, Request, Response},
            protocol::{CloseFrame, frame::coding::CloseCode},
        },
    };

    use super::*;

    type Server = WebSocketStream<tokio::net::TcpStream>;

    /// What the stand-in provider saw of the handshake
    #[derive(Debug, Default)]
    struct Handshake {
        path: String,
        api_key: Option<String>,
    }

    /// A stand-in provider that runs `script` on the one connection it accepts, or refuses the handshake with `refuse`
    async fn provider<F, Fut>(
        refuse: Option<u16>,
        script: F,
    ) -> (SocketAddr, oneshot::Receiver<Handshake>)
    where
        F: FnOnce(Server) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (seen, handshake) = oneshot::channel();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut recorded = Handshake::default();
            #[expect(
                clippy::result_large_err,
                reason = "tungstenite requires an unboxed handshake error response"
            )]
            let accepted = accept_hdr_async(stream, |request: &Request, response: Response| {
                recorded.path = request.uri().path().to_owned();
                recorded.api_key = request
                    .headers()
                    .get("api-key")
                    .map(|value| value.to_str().unwrap().to_owned());
                match refuse {
                    Some(status) => Err(ErrorResponse::new(Some("refused".to_owned()))).map_err(
                        |mut error: ErrorResponse| {
                            *error.status_mut() = status.try_into().unwrap();
                            error
                        },
                    ),
                    None => Ok(response),
                }
            })
            .await;
            let _ = seen.send(recorded);
            if let Ok(socket) = accepted {
                script(socket).await;
            }
        });
        (address, handshake)
    }

    async fn connect(address: SocketAddr, limit: MessageLimit) -> Result<WebSocket, Error> {
        let http = HttpClientPool::new(Arc::new(PublicDnsResolver))
            .client(
                &Resolution::from(&HttpSettings::default()).config,
                ClientVariant::WebSocket,
            )
            .unwrap();
        let provider = WebSocketProvider {
            http: &http,
            limit,
            connect_timeout: Some(Duration::from_secs(5)),
        };
        let target = WebSocketTarget {
            url: SecretValue::new(format!("ws://{address}/v1/live/sessions/a%3Fb/attach")),
            headers: vec![("api-key".to_owned(), SecretValue::new("provider-key"))],
        };
        provider.connect(&target).await
    }

    async fn received(script: Vec<Message>) -> Received {
        let (address, _) = provider(None, |mut socket| async move {
            for message in script {
                socket.send(message).await.unwrap();
            }
            let _ = socket.next().await;
        })
        .await;
        let socket = connect(address, MessageLimit::Bytes(64)).await.unwrap();
        socket.recv().await.unwrap()
    }

    fn closed(code: u16, reason: &str) -> Received {
        Received::Closed(Close {
            code,
            reason: reason.to_owned(),
        })
    }

    #[rstest]
    #[tokio::test]
    async fn frames_cross_unchanged_to_the_target_with_its_headers() {
        let (address, handshake) = provider(None, |mut socket| async move {
            let frame = socket.next().await.unwrap().unwrap();
            socket.send(frame).await.unwrap();
            let _ = socket.next().await;
        })
        .await;
        let socket = connect(address, MessageLimit::Unlimited).await.unwrap();

        socket
            .send("{ \"type\" : \"x\" }".to_owned())
            .await
            .unwrap();

        assert_eq!(
            socket.recv().await.unwrap(),
            Received::Frame("{ \"type\" : \"x\" }".to_owned())
        );
        let handshake = handshake.await.unwrap();
        assert_eq!(handshake.path, "/v1/live/sessions/a%3Fb/attach");
        assert_eq!(handshake.api_key.as_deref(), Some("provider-key"));
    }

    #[rstest]
    #[case::unauthorized(401)]
    #[case::rate_limited(429)]
    #[tokio::test]
    async fn a_refused_handshake_carries_the_status(#[case] status: u16) {
        let (address, _) = provider(Some(status), |_| async {}).await;

        let Err(error) = connect(address, MessageLimit::Unlimited).await else {
            panic!("the handshake should be refused");
        };

        assert_eq!(
            error.upstream_response().map(|(code, _)| code),
            Some(status)
        );
    }

    #[rstest]
    #[case::text(vec![Message::Text("a".to_owned())], Received::Frame("a".to_owned()))]
    #[case::utf8_binary(vec![Message::Binary(b"b".to_vec())], Received::Frame("b".to_owned()))]
    #[case::ping_is_skipped(vec![Message::Ping(Vec::new()), Message::Text("c".to_owned())], Received::Frame("c".to_owned()))]
    #[case::close(vec![Message::Close(Some(CloseFrame { code: CloseCode::from(4001), reason: "bye".into() }))], closed(4001, "bye"))]
    #[case::close_without_status(vec![Message::Close(None)], closed(1005, ""))]
    #[tokio::test]
    async fn each_provider_message_reaches_the_relay_as_what_it_means(
        #[case] script: Vec<Message>,
        #[case] expected: Received,
    ) {
        assert_eq!(received(script).await, expected);
    }

    #[rstest]
    #[tokio::test]
    async fn a_binary_frame_that_is_not_text_is_an_unreadable_frame() {
        let (address, _) = provider(None, |mut socket| async move {
            socket.send(Message::Binary(vec![0xff])).await.unwrap();
            let _ = socket.next().await;
        })
        .await;
        let socket = connect(address, MessageLimit::Unlimited).await.unwrap();

        assert!(socket.recv().await.unwrap_err().is_response());
    }

    #[rstest]
    #[tokio::test]
    async fn a_connection_that_ends_without_a_close_frame_is_dropped() {
        let (address, _) = provider(None, |socket| async move { drop(socket) }).await;
        let socket = connect(address, MessageLimit::Unlimited).await.unwrap();

        assert!(matches!(socket.recv().await.unwrap(), Received::Dropped(_)));
    }

    #[rstest]
    #[case::over(64, false)]
    #[case::at(65, true)]
    #[tokio::test]
    async fn a_frame_over_the_message_limit_drops_the_connection(
        #[case] limit: usize,
        #[case] delivered: bool,
    ) {
        let (address, _) = provider(None, |mut socket| async move {
            socket.send(Message::Text("x".repeat(65))).await.unwrap();
            let _ = socket.next().await;
        })
        .await;
        let socket = connect(address, MessageLimit::Bytes(limit)).await.unwrap();

        let received = socket.recv().await.unwrap();

        assert_eq!(
            matches!(received, Received::Frame(_)),
            delivered,
            "{received:?}"
        );
        assert_eq!(
            matches!(received, Received::Dropped(_)),
            !delivered,
            "{received:?}"
        );
    }

    #[rstest]
    #[tokio::test]
    async fn closing_sends_the_provider_a_close_frame() {
        let (seen, close) = oneshot::channel();
        let (address, _) = provider(None, |mut socket| async move {
            let _ = seen.send(matches!(socket.next().await, Some(Ok(Message::Close(_)))));
        })
        .await;
        let socket = connect(address, MessageLimit::Unlimited).await.unwrap();

        socket.close().await;

        assert!(close.await.unwrap());
    }
}
