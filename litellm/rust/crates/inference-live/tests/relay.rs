use std::{collections::VecDeque, convert::Infallible, net::SocketAddr, sync::Arc, time::Duration};

use futures_util::{SinkExt, StreamExt};
use litellm_http::{
    ClientVariant, HttpClientPool, HttpSettings, Resolution, media::PublicDnsResolver,
    websocket::MessageLimit,
};
use litellm_inference_live::{
    Attach, ClientStart, LiveEnd, LiveOutcome, LiveSession, Opening, read_start, relay,
};
use litellm_llms::base_llm::live::{LiveUpstream, start_for_deployment};
use litellm_llms_types::formats::live::{MeteredEvent, SessionStart};
use litellm_secret_value::SecretValue;
use litellm_ws_relay::{
    ClientSocket, Close, OpenFailure, Ungated, WebSocketClient, WebSocketProvider,
};
use parking_lot::Mutex;
use rstest::rstest;
use serde_json::{Value, json};
use tokio::{net::TcpListener, sync::oneshot};
use tokio_tungstenite::{
    WebSocketStream, accept_hdr_async,
    tungstenite::{
        Message,
        handshake::server::{ErrorResponse, Request, Response},
        protocol::{CloseFrame, Role, frame::coding::CloseCode},
    },
};

type Upstream = WebSocketStream<tokio::net::TcpStream>;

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
    F: FnOnce(Upstream) -> Fut + Send + 'static,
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

async fn text(socket: &mut Upstream) -> Value {
    match socket.next().await {
        Some(Ok(Message::Text(text))) => serde_json::from_str(&text).unwrap(),
        other => panic!("expected a text frame, got {other:?}"),
    }
}

async fn send(socket: &mut Upstream, frame: Value) {
    socket.send(Message::Text(frame.to_string())).await.unwrap();
}

async fn close(socket: &mut Upstream, code: u16) {
    socket
        .close(Some(CloseFrame {
            code: CloseCode::from(code),
            reason: "bye".into(),
        }))
        .await
        .unwrap();
}

enum Step {
    Frame(Value),
    /// Waits until the provider has sent this many frames, so a step lands after the provider's reply
    AfterReceiving(usize),
    Disconnect,
}

/// A client that sends `steps` in order, then waits for the relay to end it
#[derive(Default)]
struct Client {
    steps: Mutex<VecDeque<Step>>,
    received: Mutex<Vec<Value>>,
    closed: Mutex<Option<Close>>,
    delivered: tokio::sync::Notify,
}

impl Client {
    fn with(steps: Vec<Step>) -> Self {
        Self {
            steps: Mutex::new(steps.into()),
            ..Self::default()
        }
    }

    fn received(&self) -> Vec<Value> {
        self.received.lock().clone()
    }

    fn closed(&self) -> Option<Close> {
        self.closed.lock().clone()
    }
}

impl ClientSocket for Client {
    type Error = Infallible;

    async fn recv(&self) -> Result<Option<String>, Infallible> {
        loop {
            let step = self.steps.lock().pop_front();
            match step {
                Some(Step::Frame(frame)) => return Ok(Some(frame.to_string())),
                Some(Step::AfterReceiving(count)) => {
                    while self.received.lock().len() < count {
                        self.delivered.notified().await;
                    }
                }
                Some(Step::Disconnect) => return Ok(None),
                None => std::future::pending::<()>().await,
            }
        }
    }

    async fn send(&self, frame: String) -> Result<(), Infallible> {
        self.received
            .lock()
            .push(serde_json::from_str(&frame).unwrap());
        self.delivered.notify_waiters();
        Ok(())
    }

    async fn close(&self, close: Close) -> Result<(), Infallible> {
        *self.closed.lock() = Some(close);
        Ok(())
    }
}

fn start() -> SessionStart {
    SessionStart::parse(r#"{"type":"session.start","session":{"model":"gpt-live-1"}}"#).unwrap()
}

fn session(address: SocketAddr, opening: Opening) -> LiveSession {
    LiveSession {
        upstream: LiveUpstream {
            url: SecretValue::new(format!("ws://{address}/v1/live/sessions")),
            headers: vec![("api-key".to_owned(), SecretValue::new("provider-key"))],
        },
        opening,
        elapsed_before_connect: Duration::ZERO,
        close_deadline: Duration::from_millis(300),
    }
}

async fn run(address: SocketAddr, opening: Opening, client: &impl ClientSocket) -> LiveEnd {
    let http = HttpClientPool::new(Arc::new(PublicDnsResolver))
        .client(
            &Resolution::from(&HttpSettings::default()).config,
            ClientVariant::WebSocket,
        )
        .unwrap();
    let provider = WebSocketProvider {
        http: &http,
        limit: MessageLimit::Unlimited,
        connect_timeout: Some(Duration::from_secs(5)),
    };
    relay(&provider, session(address, opening), client, &Ungated).await
}

fn metered(frame: Value) -> MeteredEvent {
    MeteredEvent::read(&frame.to_string()).unwrap()
}

fn outcome(end: LiveEnd) -> LiveOutcome {
    match end {
        LiveEnd::Connected(outcome) => outcome,
        LiveEnd::NotConnected(cause) => panic!("the session failed to connect: {cause:?}"),
    }
}

#[rstest]
#[tokio::test]
async fn a_session_the_client_closes_relays_both_ways_and_bills_the_closed_total() {
    let (address, handshake) = provider(None, |mut socket| async move {
        assert_eq!(
            text(&mut socket).await,
            json!({"type": "session.start", "session": {"model": "gpt-live-1"}})
        );
        send(
            &mut socket,
            json!({"type": "session.started", "session": {"model": "gpt-live-1"}}),
        )
        .await;
        assert_eq!(
            text(&mut socket).await,
            json!({"type": "input_audio_buffer.append", "audio": "AAAA"})
        );
        send(
            &mut socket,
            json!({"type": "output_audio.delta", "delta": "BBBB"}),
        )
        .await;
        assert_eq!(text(&mut socket).await, json!({"type": "session.close"}));
        send(
            &mut socket,
            json!({"type": "session.closed", "usage": {"seconds": 7}}),
        )
        .await;
        close(&mut socket, 1000).await;
    })
    .await;
    let client = Client::with(vec![
        Step::AfterReceiving(1),
        Step::Frame(json!({"type": "input_audio_buffer.append", "audio": "AAAA"})),
        Step::AfterReceiving(2),
        Step::Frame(json!({"type": "session.close"})),
    ]);

    let outcome = outcome(run(address, Opening::Start(start()), &client).await);

    assert_eq!(
        handshake.await.unwrap().api_key.as_deref(),
        Some("provider-key")
    );
    assert_eq!(
        client.received(),
        vec![
            json!({"type": "session.started", "session": {"model": "gpt-live-1"}}),
            json!({"type": "output_audio.delta", "delta": "BBBB"}),
            json!({"type": "session.closed", "usage": {"seconds": 7}}),
        ]
    );
    assert_eq!(client.closed().map(|close| close.code), Some(1000));
    assert_eq!(
        outcome.events,
        vec![
            metered(json!({"type": "session.started", "session": {"model": "gpt-live-1"}})),
            metered(json!({"type": "session.closed", "usage": {"seconds": 7}})),
        ]
    );
    assert_eq!(outcome.billed, Duration::from_secs(7));
    assert!(!outcome.ended_abnormally);
}

#[rstest]
#[tokio::test]
async fn a_client_that_disconnects_mid_session_ends_it_upstream_and_still_bills_the_final_total() {
    let (finished, upstream_done) = oneshot::channel();
    let (address, _) = provider(None, |mut socket| async move {
        text(&mut socket).await;
        send(&mut socket, json!({"type": "session.started"})).await;
        send(
            &mut socket,
            json!({"type": "session.usage.updated", "usage": {"seconds": 2}}),
        )
        .await;
        assert_eq!(text(&mut socket).await, json!({"type": "session.close"}));
        send(
            &mut socket,
            json!({"type": "session.closed", "usage": {"seconds": 3}}),
        )
        .await;
        let ended = socket.next().await;
        let _ = finished.send(matches!(ended, Some(Ok(Message::Close(_)))));
    })
    .await;
    let client = Client::with(vec![Step::AfterReceiving(2), Step::Disconnect]);

    let outcome = outcome(run(address, Opening::Start(start()), &client).await);

    assert!(
        upstream_done.await.unwrap(),
        "the relay closes the provider's socket"
    );
    assert_eq!(
        client.received().len(),
        2,
        "nothing reaches a client that is gone"
    );
    assert_eq!(outcome.billed, Duration::from_secs(3));
    assert_eq!(
        outcome.events.last(),
        Some(&metered(
            json!({"type": "session.closed", "usage": {"seconds": 3}})
        ))
    );
    assert!(!outcome.ended_abnormally);
}

#[rstest]
#[tokio::test]
async fn a_refused_handshake_tells_the_client_the_status_as_a_live_error_event() {
    let (status, code) = (401, 1008);
    let (address, _) = provider(Some(status), |_| async {}).await;
    let client = Client::with(vec![]);

    let end = run(address, Opening::Start(start()), &client).await;

    assert_eq!(end, LiveEnd::NotConnected(OpenFailure::Refused { status }));
    let message = format!("Upstream realtime handshake rejected with HTTP {status}");
    assert_eq!(
        client.received(),
        vec![json!({"type": "error", "error": {"type": "server_error", "message": message}})]
    );
    assert_eq!(
        client.closed(),
        Some(Close {
            code,
            reason: message
        })
    );
}

#[rstest]
#[tokio::test]
async fn the_client_is_closed_normally_when_the_provider_lingers_after_session_closed() {
    let (address, _) = provider(None, |mut socket| async move {
        text(&mut socket).await;
        send(
            &mut socket,
            json!({"type": "session.closed", "usage": {"seconds": 1}}),
        )
        .await;
        let _ = socket.next().await;
    })
    .await;
    let client = Client::with(vec![]);

    let outcome = outcome(run(address, Opening::Start(start()), &client).await);

    assert_eq!(client.closed().map(|close| close.code), Some(1000));
    assert_eq!(outcome.billed, Duration::from_secs(1));
}

#[rstest]
#[case::metering(Some(Duration::from_secs(4)), 6, json!({"type": "session.closed", "usage": {"seconds": 6.0}}))]
#[case::not_metering(None, 0, json!({"type": "session.closed", "usage": {"seconds": 10}}))]
#[tokio::test]
async fn a_join_attaches_without_a_start_frame_and_bills_only_when_it_meters(
    #[case] metered: Option<Duration>,
    #[case] billed_seconds: u64,
    #[case] closed: Value,
) {
    let (address, handshake) = provider(None, |mut socket| async move {
        send(
            &mut socket,
            json!({"type": "session.closed", "usage": {"seconds": 10}}),
        )
        .await;
        close(&mut socket, 1000).await;
    })
    .await;
    let client = Client::with(vec![]);
    let attach = Attach {
        session_id: "sess_1".to_owned(),
        metered,
    };

    let outcome = outcome(run(address, Opening::Attach(attach), &client).await);

    assert_eq!(
        handshake.await.unwrap().path,
        "/v1/live/sessions/sess_1/attach"
    );
    assert_eq!(outcome.billed, Duration::from_secs(billed_seconds));
    assert_eq!(outcome.events, vec![self::metered(closed)]);
}

#[rstest]
#[tokio::test]
async fn a_rust_client_socket_relays_the_selected_model_and_retains_final_usage() {
    let (address, _) = provider(None, |mut socket| async move {
        assert_eq!(
            text(&mut socket).await,
            json!({"type":"session.start","session":{"model":"deployment","voice":"test"}})
        );
        send(&mut socket, json!({"type":"session.started"})).await;
        assert_eq!(text(&mut socket).await, json!({"type":"session.close"}));
        send(
            &mut socket,
            json!({"type":"session.closed","usage":{"seconds":7}}),
        )
        .await;
        close(&mut socket, 1000).await;
    })
    .await;
    let (server, peer) = tokio::io::duplex(4096);
    let client =
        WebSocketClient::new(WebSocketStream::from_raw_socket(server, Role::Server, None).await);
    let mut peer = WebSocketStream::from_raw_socket(peer, Role::Client, None).await;
    let host = async {
        let ClientStart::Requested(start) = read_start(&client).await.unwrap() else {
            panic!("expected a Live session request");
        };
        assert_eq!(start.session.model, "alias");
        let opening = Opening::Start(start_for_deployment(start, "deployment"));
        outcome(run(address, opening, &client).await)
    };
    let caller = async {
        let start = json!({"type":"session.start","session":{"model":"alias","voice":"test"}});
        peer.send(Message::Text(start.to_string())).await.unwrap();
        assert_eq!(
            peer.next().await.unwrap().unwrap(),
            Message::Text(json!({"type":"session.started"}).to_string())
        );
        peer.send(Message::Text(r#"{"type":"session.close"}"#.into()))
            .await
            .unwrap();
        let closed = peer.next().await.unwrap().unwrap().into_text().unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&closed).unwrap()["usage"]["seconds"],
            7
        );
        let Message::Close(Some(close)) = peer.next().await.unwrap().unwrap() else {
            panic!("expected a server close");
        };
        assert_eq!(close.code, CloseCode::Normal);
    };
    let (outcome, ()) =
        tokio::time::timeout(Duration::from_secs(5), async { tokio::join!(host, caller) })
            .await
            .expect("the relay should finish without the client disconnecting");
    assert_eq!(outcome.billed, Duration::from_secs(7));
    assert!(!outcome.ended_abnormally);
}
