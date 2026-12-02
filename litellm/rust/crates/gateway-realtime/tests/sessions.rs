//! Whole sessions through the router: a client's socket on one side, a provider's on the other.

use std::{collections::HashMap, net::SocketAddr, sync::Arc};

use axum::http::{HeaderMap, StatusCode};
use futures_util::{SinkExt, StreamExt};
use litellm_env::Lookup;
use litellm_gateway_realtime::{Realtime, router};
use litellm_http::{HttpClientPool, HttpSettings, Resolution, media::PublicDnsResolver};
use rstest::{fixture, rstest};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::oneshot,
};
use tokio_tungstenite::{
    WebSocketStream, accept_hdr_async, client_async,
    tungstenite::{
        self, Message,
        client::IntoClientRequest,
        handshake::server::{ErrorResponse, Request, Response},
        protocol::{CloseFrame, frame::coding::CloseCode},
    },
};

const PROVIDER_KEY: &str = "provider-key";

struct Variables(HashMap<&'static str, String>);

impl Lookup for Variables {
    fn get(&self, name: &str) -> Option<String> {
        self.0.get(name).cloned()
    }
}

/// What the provider was asked to open, and the session it then held.
struct Opened {
    target: String,
    headers: HeaderMap,
    socket: WebSocketStream<TcpStream>,
}

/// A provider that opens one session, or refuses it with `refusal`.
async fn provider(refusal: Option<StatusCode>) -> (SocketAddr, oneshot::Receiver<Opened>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (opened, session) = oneshot::channel();
    tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let (asked, read) = std::sync::mpsc::channel();
        #[expect(
            clippy::result_large_err,
            reason = "tungstenite's handshake callback names this error type"
        )]
        let answer = move |request: &Request, response: Response| match refusal {
            Some(status) => {
                let mut refused = ErrorResponse::new(Some("the provider refused".to_owned()));
                *refused.status_mut() = status;
                Err(refused)
            }
            None => {
                asked
                    .send((request.uri().to_string(), request.headers().clone()))
                    .unwrap();
                Ok(response)
            }
        };
        if let Ok(socket) = accept_hdr_async(stream, answer).await {
            let (target, headers) = read.recv().unwrap();
            opened
                .send(Opened {
                    target,
                    headers,
                    socket,
                })
                .ok();
        }
    });
    (address, session)
}

/// The gateway's router on a listener, reading `variables` as its environment.
async fn gateway(variables: impl IntoIterator<Item = (&'static str, String)>) -> SocketAddr {
    let realtime = Arc::new(Realtime {
        environment: Arc::new(Variables(variables.into_iter().collect())),
        pool: Arc::new(HttpClientPool::new(Arc::new(PublicDnsResolver))),
        http: Resolution::from(&HttpSettings::default()).config,
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, router(realtime)).await });
    address
}

/// A gateway that holds Deepgram's key and reaches Deepgram at `provider`.
async fn deepgram_gateway(provider: SocketAddr) -> SocketAddr {
    gateway([
        ("DEEPGRAM_API_KEY", PROVIDER_KEY.to_owned()),
        ("DEEPGRAM_API_BASE", format!("ws://{provider}")),
    ])
    .await
}

async fn connect(
    gateway: SocketAddr,
    target: &str,
) -> Result<WebSocketStream<TcpStream>, Box<tungstenite::Error>> {
    let mut request = format!("ws://{gateway}{target}")
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert("authorization", "Token sk-client".parse().unwrap());
    let stream = TcpStream::connect(gateway).await.unwrap();
    client_async(request, stream)
        .await
        .map(|(socket, _)| socket)
        .map_err(Box::new)
}

/// An open session: the client's end and the provider's.
struct Session {
    client: WebSocketStream<TcpStream>,
    opened: Opened,
}

#[fixture]
async fn session() -> Session {
    let (provider, opened) = provider(None).await;
    let gateway = deepgram_gateway(provider).await;
    let client = connect(
        gateway,
        "/deepgram/v1/listen?model=nova-3&sample_rate=16000",
    )
    .await
    .unwrap();
    Session {
        client,
        opened: opened.await.unwrap(),
    }
}

fn close(code: u16, reason: &'static str) -> Message {
    Message::Close(Some(CloseFrame {
        code: CloseCode::from(code),
        reason: reason.into(),
    }))
}

#[rstest]
#[tokio::test]
async fn the_provider_is_asked_with_its_own_key_and_the_client_s_query(
    #[future(awt)] session: Session,
) {
    let opened = session.opened;
    assert_eq!(opened.target, "/v1/listen?model=nova-3&sample_rate=16000");
    assert_eq!(
        opened.headers.get("authorization").unwrap(),
        &format!("Token {PROVIDER_KEY}")
    );
}

#[rstest]
#[case::text(Message::Text(r#"{"type":"KeepAlive"}"#.to_owned()))]
#[case::binary(Message::Binary(vec![0, 1, 2, 255]))]
#[case::empty_binary(Message::Binary(Vec::new()))]
#[tokio::test]
async fn a_client_frame_reaches_the_provider_as_sent(
    #[future(awt)] mut session: Session,
    #[case] frame: Message,
) {
    session.client.send(frame.clone()).await.unwrap();
    assert_eq!(session.opened.socket.next().await.unwrap().unwrap(), frame);
}

#[rstest]
#[case::text(Message::Text(r#"{"type":"Results","duration":1.5}"#.to_owned()))]
#[case::binary(Message::Binary(vec![9, 8, 7]))]
#[tokio::test]
async fn a_provider_frame_reaches_the_client_as_sent(
    #[future(awt)] mut session: Session,
    #[case] frame: Message,
) {
    session.opened.socket.send(frame.clone()).await.unwrap();
    assert_eq!(session.client.next().await.unwrap().unwrap(), frame);
}

#[rstest]
#[tokio::test]
async fn frames_keep_their_order_in_each_direction(#[future(awt)] mut session: Session) {
    let sent: Vec<Message> = (0..50u8)
        .map(|chunk| Message::Binary(vec![chunk]))
        .collect();
    let mut frames = futures_util::stream::iter(sent.clone().into_iter().map(Ok));
    session.client.send_all(&mut frames).await.unwrap();
    let received: Vec<Message> = session
        .opened
        .socket
        .by_ref()
        .take(sent.len())
        .map(Result::unwrap)
        .collect()
        .await;
    assert_eq!(received, sent);
}

#[rstest]
#[tokio::test]
async fn the_provider_s_close_reaches_the_client_with_its_code_and_reason(
    #[future(awt)] mut session: Session,
) {
    session
        .opened
        .socket
        .send(close(1008, "insufficient credits"))
        .await
        .unwrap();
    assert_eq!(
        session.client.next().await.unwrap().unwrap(),
        close(1008, "insufficient credits")
    );
}

#[rstest]
#[tokio::test]
async fn the_client_s_close_reaches_the_provider_with_its_code_and_reason(
    #[future(awt)] mut session: Session,
) {
    session.client.send(close(4000, "done")).await.unwrap();
    assert_eq!(
        session.opened.socket.next().await.unwrap().unwrap(),
        close(4000, "done")
    );
}

#[rstest]
#[tokio::test]
async fn a_client_that_closes_is_answered_with_a_close(#[future(awt)] mut session: Session) {
    session.client.send(close(1000, "")).await.unwrap();
    let mut provider = session.opened.socket;
    tokio::spawn(async move { while provider.next().await.is_some() {} });
    assert!(matches!(
        session.client.next().await,
        Some(Ok(Message::Close(_)))
    ));
}

/// The code of the close `frame` is, or `None` when it is no close.
fn close_code(frame: Option<Result<Message, tungstenite::Error>>) -> Option<u16> {
    match frame {
        Some(Ok(Message::Close(Some(close)))) => Some(close.code.into()),
        _ => None,
    }
}

#[rstest]
#[tokio::test]
async fn a_client_that_goes_away_closes_the_provider_s_session_as_gone(
    #[future(awt)] mut session: Session,
) {
    drop(session.client);
    assert_eq!(close_code(session.opened.socket.next().await), Some(1001));
}

#[rstest]
#[tokio::test]
async fn a_provider_that_goes_away_closes_the_client_s_session_as_gone(
    #[future(awt)] mut session: Session,
) {
    drop(session.opened);
    assert_eq!(close_code(session.client.next().await), Some(1001));
}

#[rstest]
#[tokio::test]
async fn a_provider_that_breaks_the_protocol_closes_the_client_s_session_as_a_protocol_error(
    #[future(awt)] mut session: Session,
) {
    use tokio::io::AsyncWriteExt;

    // A frame header with the reserved bits set, which no extension here negotiates.
    let stream = session.opened.socket.get_mut();
    stream.write_all(&[0xF1, 0x00]).await.unwrap();
    stream.flush().await.unwrap();
    assert_eq!(close_code(session.client.next().await), Some(1002));
}

fn refused_with(error: &tungstenite::Error) -> StatusCode {
    match error {
        tungstenite::Error::Http(response) => response.status(),
        other => panic!("the handshake did not end on an HTTP answer: {other}"),
    }
}

#[rstest]
#[case::bad_request(StatusCode::BAD_REQUEST)]
#[case::payment_required(StatusCode::PAYMENT_REQUIRED)]
#[tokio::test]
async fn a_provider_s_refusal_answers_the_handshake_with_its_status(#[case] status: StatusCode) {
    let (provider, _) = provider(Some(status)).await;
    let gateway = deepgram_gateway(provider).await;
    let refused = connect(gateway, "/deepgram/v1/listen").await.unwrap_err();
    assert_eq!(refused_with(&refused), status);
}

#[tokio::test]
async fn a_provider_that_cannot_be_reached_answers_bad_gateway() {
    let unbound = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = unbound.local_addr().unwrap();
    drop(unbound);
    let gateway = deepgram_gateway(address).await;
    let refused = connect(gateway, "/deepgram/v1/listen").await.unwrap_err();
    assert_eq!(refused_with(&refused), StatusCode::BAD_GATEWAY);
}

#[tokio::test]
async fn a_provider_whose_key_is_unset_opens_no_session() {
    let gateway = gateway([]).await;
    let refused = connect(gateway, "/mistral/v1/audio/transcriptions/realtime")
        .await
        .unwrap_err();
    assert_eq!(refused_with(&refused), StatusCode::INTERNAL_SERVER_ERROR);
}

#[tokio::test]
async fn a_plain_get_is_no_session() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let gateway = gateway([("DEEPGRAM_API_KEY", PROVIDER_KEY.to_owned())]).await;
    let mut stream = TcpStream::connect(gateway).await.unwrap();
    stream
        .write_all(
            b"GET /deepgram/v1/listen HTTP/1.1\r\nhost: gateway\r\nconnection: close\r\n\r\n",
        )
        .await
        .unwrap();
    let mut answer = String::new();
    stream.read_to_string(&mut answer).await.unwrap();
    assert!(answer.starts_with("HTTP/1.1 400 "), "{answer}");
}
