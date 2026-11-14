//! The WebSocket passthrough over a real socket (plan P4 Task 26; design §8.18.9): an upgrade to
//! a registered path is served before the router sees it, the caller is authenticated before the
//! connection is accepted on every ws entry point, and the frame limit and the handshake header
//! cap hold.
//!
//! D2 exception (plan Global Constraints): the upstream is a local WebSocket server
//! (`app::passthrough::WsUpstream`); the route table, auth, admission, egress and settlement run
//! for real. The five provider routes are shaped as the server will wire them (plan Task 27).

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::http::{StatusCode, header};
use futures_util::{SinkExt, StreamExt};
use litellm_api_http::passthrough::{attach, attach_sockets};
use litellm_app::passthrough::{Audience, Hit, SocketConfig, UsageSpec};
use litellm_domain::passthrough::route::HttpMethod::Get;
use litellm_domain::passthrough::usage::Handler;
use litellm_ports::passthrough::{EndpointAuth, PassthroughRepo};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, tungstenite};

use super::inference::Site;
use crate::app::admission::e2e::Setup;
use crate::app::passthrough::{WsUpstream, draft, sockets_for, wire};
use crate::support::bounded;

type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct Fixture {
    site: Site,
    ws: WsUpstream,
    addr: SocketAddr,
}

async fn serve(app: Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
    });
    addr
}

/// Each provider route of the legacy gateway with the handler that reads its usage, then a
/// plain registry route.
const ENTRY_POINTS: [(&str, &str, Option<Handler>); 6] = [
    (
        "/openai/ws",
        "/openai/ws/v1/realtime",
        Some(Handler::Openai),
    ),
    (
        "/openai_passthrough",
        "/openai_passthrough/v1/realtime",
        Some(Handler::Openai),
    ),
    (
        "/deepgram/listen",
        "/deepgram/listen",
        Some(Handler::DeepgramListen),
    ),
    (
        "/deepgram/v1/listen",
        "/deepgram/v1/listen",
        Some(Handler::DeepgramListen),
    ),
    ("/anthropic/ws", "/anthropic/ws", Some(Handler::Anthropic)),
    ("/pt/registry", "/pt/registry/stream", None),
];

async fn open(
    case: &str,
    anonymous_per_minute: u64,
    tune: impl FnOnce(&mut SocketConfig),
) -> Fixture {
    let site = Site::open(case, Setup::default(), 100).await;
    let wiring = wire(&site.rig, anonymous_per_minute);
    let ws = WsUpstream::start().await;
    for (registered, _, _) in ENTRY_POINTS {
        let mut d = draft(registered, &ws.http_url());
        d.max_cost_per_request = Some("1".parse().unwrap());
        wiring
            .repo
            .write(
                litellm_domain::ids::PassthroughEndpointId::new(ulid::Ulid::new()),
                None,
                &d,
            )
            .await
            .unwrap();
    }
    let mut open_endpoint = draft("/pt/open", &ws.http_url());
    open_endpoint.auth = EndpointAuth::None;
    wiring
        .repo
        .write(
            litellm_domain::ids::PassthroughEndpointId::new(ulid::Ulid::new()),
            None,
            &open_endpoint,
        )
        .await
        .unwrap();
    let other_org = site.rig.other_org().await;
    let mut theirs = draft("/pt/theirs", &ws.http_url());
    theirs.org = Some(other_org);
    wiring
        .repo
        .write(
            litellm_domain::ids::PassthroughEndpointId::new(ulid::Ulid::new()),
            None,
            &theirs,
        )
        .await
        .unwrap();
    wiring.config.reload().await.unwrap();

    let org = site.rig.org();
    let mut targets = Vec::new();
    for (_, requested, handler) in ENTRY_POINTS {
        let Hit::Endpoint(target) = wiring.table.lookup(Get, requested, Audience::Org(org)) else {
            panic!("{requested} is registered");
        };
        let mut target = (*target).clone();
        if let Some(handler) = handler {
            target.usage = UsageSpec::Provider(handler);
        }
        targets.push(Arc::new(target));
    }
    let Hit::Endpoint(open) = wiring.table.lookup(Get, "/pt/open/s", Audience::Global) else {
        panic!("/pt/open/s is registered");
    };
    targets.push(open);
    let Hit::Endpoint(theirs) = wiring
        .table
        .lookup(Get, "/pt/theirs/s", Audience::Org(other_org))
    else {
        panic!("the other organization's route is registered");
    };
    targets.push(theirs);
    drop(wiring.table.replace(targets));

    let mut cfg = SocketConfig::default();
    tune(&mut cfg);
    let sockets = sockets_for(&site.rig, &wiring.service, cfg);
    let app = attach_sockets(
        attach(site.app.clone(), Arc::clone(&wiring.service)),
        sockets,
    );
    let addr = serve(app).await;
    Fixture { site, ws, addr }
}

async fn connect(
    addr: SocketAddr,
    path: &str,
    key: Option<&str>,
    padding: usize,
) -> Result<Ws, tungstenite::Error> {
    let mut req = format!("ws://{addr}{path}").into_client_request().unwrap();
    if let Some(key) = key {
        req.headers_mut().insert(
            header::AUTHORIZATION,
            format!("Bearer {key}").parse().unwrap(),
        );
    }
    if padding > 0 {
        req.headers_mut()
            .insert("x-padding", "p".repeat(padding).parse().unwrap());
    }
    tokio_tungstenite::connect_async(req)
        .await
        .map(|(socket, _)| socket)
}

fn refused_with(result: Result<Ws, tungstenite::Error>) -> StatusCode {
    match result {
        Err(tungstenite::Error::Http(response)) => response.status(),
        Err(other) => panic!("the handshake failed in another way: {other}"),
        Ok(_) => panic!("the connection was accepted"),
    }
}

async fn ledger_rows(f: &Fixture) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
        .fetch_one(f.site.rig.pg())
        .await
        .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ws_passthrough_unauthenticated_upgrade_refused_before_accept() {
    bounded(async {
        let f = open("pt_ws_unauth", 1000, |_| {}).await;
        let mut paths: Vec<&str> = ENTRY_POINTS
            .iter()
            .map(|(_, requested, _)| *requested)
            .collect();
        paths.push("/pt/theirs/s");
        for path in &paths {
            assert_eq!(
                refused_with(connect(f.addr, path, None, 0).await),
                StatusCode::UNAUTHORIZED,
                "{path}: no credentials"
            );
            assert_eq!(
                refused_with(connect(f.addr, path, Some("sk-not-a-real-key"), 0).await),
                StatusCode::UNAUTHORIZED,
                "{path}: an unknown key"
            );
        }
        assert_eq!(f.ws.connections(), 0, "nothing was connected upstream");
        assert_eq!(
            ledger_rows(&f).await,
            0,
            "a refused upgrade reserved nothing"
        );

        assert_eq!(
            refused_with(connect(f.addr, "/pt/theirs/s", Some(f.site.key()), 0).await),
            StatusCode::NOT_FOUND,
            "another organization's endpoint does not exist for this caller"
        );
        assert_eq!(f.ws.connections(), 0);

        let served = &paths[..ENTRY_POINTS.len()];
        for path in served {
            let mut socket = connect(f.addr, path, Some(f.site.key()), 0)
                .await
                .unwrap_or_else(|error| panic!("{path}: {error}"));
            socket.close(None).await.ok();
        }
        assert_eq!(f.ws.connections(), served.len());
        f.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ws_passthrough_anonymous_endpoint_is_throttled_per_ip_and_unbilled() {
    bounded(async {
        let f = open("pt_ws_anon", 1, |_| {}).await;
        let mut first = connect(f.addr, "/pt/open/s", None, 0)
            .await
            .expect("an endpoint that needs no key accepts an anonymous caller");
        first.close(None).await.ok();
        assert_eq!(
            refused_with(connect(f.addr, "/pt/open/s", None, 0).await),
            StatusCode::TOO_MANY_REQUESTS,
            "the second caller from the same address is over the limit"
        );
        assert_eq!(f.ws.connections(), 1);
        assert_eq!(
            ledger_rows(&f).await,
            0,
            "an anonymous session is not billed"
        );
        f.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ws_passthrough_frame_limit_and_handshake_header_cap_hold() {
    bounded(async {
        let f = open("pt_ws_limits", 1000, |cfg| {
            cfg.max_message_bytes = 64 * 1024
        })
        .await;
        assert_eq!(
            refused_with(connect(f.addr, "/anthropic/ws", Some(f.site.key()), 64 * 1024).await),
            StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE,
            "the headers are capped before the caller is authenticated"
        );
        assert_eq!(f.ws.connections(), 0);

        let mut socket = connect(f.addr, "/anthropic/ws", Some(f.site.key()), 0)
            .await
            .unwrap();
        socket
            .send(tungstenite::Message::Text(r#"{"ping":1}"#.into()))
            .await
            .unwrap();
        for _ in 0..200 {
            if !f.ws.received().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(
            f.ws.received().len(),
            1,
            "a frame within the limit reaches the upstream"
        );
        socket
            .send(tungstenite::Message::Text("x".repeat(64 * 1024 + 1).into()))
            .await
            .unwrap();
        let code = loop {
            match tokio::time::timeout(Duration::from_secs(20), socket.next())
                .await
                .expect("the socket answered in time")
            {
                Some(Ok(tungstenite::Message::Close(frame))) => break frame.map(|f| f.code),
                Some(Ok(_)) => {}
                Some(Err(_)) | None => break None,
            }
        };
        assert_eq!(code, Some(CloseCode::Size));
        assert_eq!(
            f.ws.received().len(),
            1,
            "the oversized frame never reached the upstream"
        );
        f.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ws_passthrough_accepts_the_sdk_subprotocol_key_and_never_sends_it_upstream() {
    bounded(async {
        let f = open("pt_ws_subprotocol", 1000, |_| {}).await;
        let key = f.site.key().to_owned();
        let with_protocols = |protocols: String| {
            let addr = f.addr;
            async move {
                let mut req = format!("ws://{addr}/pt/registry/stream")
                    .into_client_request()
                    .unwrap();
                req.headers_mut()
                    .insert("sec-websocket-protocol", protocols.parse().unwrap());
                tokio_tungstenite::connect_async(req)
                    .await
                    .map(|(socket, _)| socket)
            }
        };
        let mut socket = with_protocols(format!("chat, openai-insecure-api-key.{key}"))
            .await
            .unwrap_or_else(|error| panic!("{error}"));
        socket.close(None).await.ok();
        assert_eq!(
            refused_with(
                with_protocols("chat, openai-insecure-api-key.sk-not-a-real-key".to_owned()).await
            ),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            refused_with(with_protocols("chat, openai-insecure-api-key.".to_owned()).await),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(f.ws.connections(), 1);
        for handshake in f.ws.handshakes() {
            assert!(
                !format!("{:?}", handshake.headers).contains(&key),
                "the key went upstream: {:?}",
                handshake.headers
            );
        }
        f.site.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn ws_passthrough_never_selects_or_forwards_a_key_bearing_subprotocol() {
    bounded(async {
        let f = open("pt_ws_key_not_selected", 1000, |_| {}).await;
        let key = f.site.key().to_owned();
        let mut req = format!("ws://{}/pt/registry/stream", f.addr)
            .into_client_request()
            .unwrap();
        req.headers_mut().insert(
            "sec-websocket-protocol",
            format!("openai-insecure-api-key.{key}, chat")
                .parse()
                .unwrap(),
        );
        let (mut socket, response) = tokio_tungstenite::connect_async(req)
            .await
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(
            response
                .headers()
                .get("sec-websocket-protocol")
                .map(|value| value.to_str().unwrap()),
            Some("chat"),
            "the key-bearing token is offered first and still never selected"
        );
        assert!(!format!("{response:?}").contains(&key));
        socket.close(None).await.ok();
        for handshake in f.ws.handshakes() {
            assert!(
                !format!("{:?}", handshake.headers).contains(&key),
                "the key went upstream: {:?}",
                handshake.headers
            );
        }
        f.site.close().await;
    })
    .await;
}
