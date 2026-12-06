//! Rolling release of two instances over one PostgreSQL and one Redis (design §13 "长连接与发布").
//! Each instance in turn is drained through `/health/drain`, signalled with SIGTERM and replaced,
//! while the other keeps serving. The ordinary call class is covered here: the call in flight
//! when the drain starts completes, new work is refused by the draining instance, the process
//! leaves within the worst shutdown time and every acknowledged call is in the ledger. Realtime
//! and Responses WebSockets, MCP resumption, background Responses and async jobs are covered by
//! their own app-level cases and are listed in the live acceptance register as open for a
//! process-level drill.

use std::time::{Duration, Instant};

use litellm_test_suite::http_fixture::LocalHttp;
use litellm_test_suite::server::ServerProcess;
use litellm_test_suite::sql_checks::backlog;
use serial_test::serial;

use super::support::{chat, ledger_totals};
use crate::server::p3_wiring::{DEFAULT_UPSTREAM_MODEL, Gateway, Upstream};
use crate::server::{STARTUP, set};

/// `[server] shutdown_grace` of the test fixture.
const GRACE: Duration = Duration::from_secs(5);
/// Worst shutdown time: two graces and a margin (P3 E-T26-3).
pub(super) const WORST_SHUTDOWN: Duration = Duration::from_secs(2 * GRACE.as_secs() + 5);
const UPSTREAM_DELAY: Duration = Duration::from_secs(2);
const DRAIN_TOKEN: &str = "drain-token-for-the-rolling-drill";

fn with_drain_token(config: &mut toml::Table) {
    set(
        config,
        "server.drain_token",
        toml::Value::String(DRAIN_TOKEN.to_owned()),
    );
}

async fn drain(server: &ServerProcess) -> serde_json::Value {
    let reply = LocalHttp::new(Duration::from_secs(60))
        .unwrap()
        .get(
            &format!("{}/health/drain", server.base_url()),
            &[("X-Drain-Token", DRAIN_TOKEN)],
        )
        .await
        .unwrap();
    assert_eq!(reply.status, 200);
    serde_json::from_slice(&reply.body).unwrap()
}

/// Rolls `server` while `other_port` keeps serving: a call is in flight, the drain waits for it,
/// the draining instance refuses new work, and the process exits within the worst shutdown time.
/// Returns how many calls were acknowledged (status 200).
async fn roll(
    server: &mut ServerProcess,
    other_port: u16,
    key: &str,
    upstream: &Upstream,
    calls_before: usize,
) -> i64 {
    let port = server.port();
    let in_flight = tokio::spawn({
        let key = key.to_owned();
        async move { chat(port, &key).await }
    });
    upstream.wait_for_calls(calls_before + 1).await;
    let drained = drain(server).await;
    assert_eq!(drained["status"], "drained", "{drained}");
    let (status, _, body) = in_flight.await.unwrap();
    assert_eq!(
        status, 200,
        "the call in flight when the drain began: {body}"
    );
    let (refused, _, body) = chat(port, key).await;
    assert_ne!(
        refused, 200,
        "a draining instance admitted new work: {body}"
    );
    assert_eq!(
        upstream.calls(),
        calls_before + 1,
        "a refused call reached the upstream"
    );
    let (status, _, body) = chat(other_port, key).await;
    assert_eq!(status, 200, "the other instance stopped serving: {body}");
    let began = Instant::now();
    server.sigterm().unwrap();
    let exit = server.wait_exit(WORST_SHUTDOWN).await.unwrap();
    assert_eq!(exit.code(), Some(0), "{}", server.output_text());
    assert!(began.elapsed() <= WORST_SHUTDOWN);
    2
}

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rolling_restart_drains_ordinary_calls_within_the_grace() {
    let upstream = Upstream::start(UPSTREAM_DELAY).await;
    let mut gateway = Gateway::open_configured(
        "e2e_drills_rolling",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, config| with_drain_token(config),
    )
    .await;
    let key = gateway.key().to_owned();
    let mut second = gateway.spawn_peer("e2e_drills_rolling_second", with_drain_token);
    second.wait_ready(STARTUP).await.unwrap();
    gateway.wait_for_group(&second).await;

    let mut acknowledged = 0;
    // First the original instance, with the second one serving.
    let other = second.port();
    acknowledged += roll(&mut gateway.server, other, &key, &upstream, 0).await;
    let replacement = gateway.spawn_peer("e2e_drills_rolling_replacement", with_drain_token);
    replacement.wait_ready(STARTUP).await.unwrap();
    gateway.wait_for_group(&replacement).await;
    // Then the second instance, with the replacement serving.
    acknowledged += roll(&mut second, replacement.port(), &key, &upstream, 2).await;

    // Everything that was acknowledged is in the ledger, settled, and nothing is uncertain.
    let deadline = Instant::now() + Duration::from_secs(20);
    let expected = acknowledged;
    loop {
        let settled = ledger_totals(gateway.pool()).await.spend_events;
        if settled == expected {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "{settled} settled operations for {expected} acknowledged calls"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let counts = backlog(gateway.pool()).await.unwrap();
    assert_eq!((counts.uncertain, counts.old_non_terminal), (0, 0));
    assert_eq!(
        ledger_totals(gateway.pool()).await.reserved,
        rust_decimal::Decimal::ZERO
    );
}

/// Background Responses (design 13, 8.18.4.1): a background execution that outlasts
/// `shutdown_grace` is cancelled upstream by the draining instance and settled as `failed`
/// (`gateway_shutdown`) with `partial_evidence`; there is no hand-over to another instance. The
/// other instance serves the final state.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rolling_restart_fails_a_background_response_that_outlasts_the_grace() {
    // The upstream sends its first chunk and holds the stream open: the response is mid-run, with
    // output the gateway has forwarded, when the grace ends (design §8.18.4.1).
    let upstream = crate::server::p4_wiring::StallingUpstream::start().await;
    let mut gateway = Gateway::open_configured(
        "e2e_drills_rolling_background",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, _| {},
    )
    .await;
    let key = gateway.key().to_owned();
    let peer = gateway.spawn_peer("e2e_drills_rolling_background_peer", |_| {});
    peer.wait_ready(STARTUP).await.unwrap();
    gateway.wait_for_group(&peer).await;

    let client = LocalHttp::new(Duration::from_secs(60)).unwrap();
    let bearer = format!("Bearer {key}");
    let created = client
        .post(
            &format!("{}/v1/responses", gateway.server().base_url()),
            &[
                ("authorization", bearer.as_str()),
                ("content-type", "application/json"),
            ],
            r#"{"model":"chat-main","input":"hi","background":true,"store":true}"#,
        )
        .await
        .unwrap();
    let status = created.status;
    let body: serde_json::Value = serde_json::from_slice(&created.body).unwrap();
    assert!(status == 200 || status == 202, "{status} {body}");
    let id = body["id"].as_str().unwrap().to_owned();
    upstream
        .wait_for_call(|| gateway.server.output_text())
        .await;

    gateway.server.sigterm().unwrap();
    let exit = gateway.server.wait_exit(WORST_SHUTDOWN).await.unwrap();
    assert_eq!(exit.code(), Some(0), "{}", gateway.server.output_text());

    let deadline = Instant::now() + Duration::from_secs(30);
    let ended = loop {
        let read = client
            .get(
                &format!("{}/v1/responses/{id}", peer.base_url()),
                &[("authorization", bearer.as_str())],
            )
            .await
            .unwrap();
        let read: serde_json::Value = serde_json::from_slice(&read.body).unwrap_or_default();
        if read["status"] == "failed" {
            break read;
        }
        assert!(
            Instant::now() < deadline,
            "the response never ended: {read}; the gateway wrote:\n{}",
            gateway.server.output_text()
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    };
    assert_eq!(ended["error"]["code"], "gateway_shutdown", "{ended}");
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let settled = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations
                WHERE state = 'settled' AND settlement_basis = 'partial_evidence'"#
        )
        .fetch_one(gateway.pool())
        .await
        .unwrap();
        if settled == 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "no partial-evidence settlement, found {settled}"
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

/// WebSocket sessions (design 13, 8.18.5.4): the session form is shared by the realtime sockets and
/// the WebSocket passthrough. The drill uses the passthrough, which the suite can serve with its
/// local WebSocket upstream (`app::passthrough::ws::WsUpstream`): a client session open when the
/// instance is signalled is ended, the process leaves within the worst shutdown time, and no
/// operation is left reserved or dispatched. The `/v1/realtime` route itself has no local
/// upstream, so it stays a live case.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rolling_restart_ends_a_websocket_session_and_leaves_no_open_operation() {
    use futures_util::StreamExt;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;

    let upstream = Upstream::start(Duration::ZERO).await;
    let ws = crate::app::passthrough::ws::WsUpstream::start().await;
    let mut gateway = Gateway::open_configured(
        "e2e_drills_rolling_ws",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, config| {
            set(config, "passthrough.route_reload_seconds", 1.into());
        },
    )
    .await;
    let key = gateway.key().to_owned();
    let credential =
        sqlx::query_scalar!(r#"SELECT id AS "id!" FROM credentials WHERE name = 'mistral-main'"#)
            .fetch_one(gateway.pool())
            .await
            .unwrap();
    sqlx::query!(
        "INSERT INTO passthrough_endpoints (id, org_id, path, target, inject_credential_id, allow_streaming, cost_per_request)
         VALUES ($1, NULL, '/pt/ws', $2, $3, true, 0)",
        litellm_infra_postgres::ids::to_uuid(ulid::Ulid::new()),
        ws.http_url(),
        credential
    )
    .execute(gateway.pool())
    .await
    .unwrap();

    let mut request = format!("ws://127.0.0.1:{}/pt/ws", gateway.port())
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert("authorization", format!("Bearer {key}").parse().unwrap());
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut socket = loop {
        match tokio_tungstenite::connect_async(request.clone()).await {
            Ok((socket, _)) => break socket,
            Err(error) => {
                assert!(
                    Instant::now() < deadline,
                    "the WebSocket route never served: {error}"
                );
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
        }
    };
    let deadline = Instant::now() + Duration::from_secs(10);
    while ws.connections() == 0 {
        assert!(
            Instant::now() < deadline,
            "the gateway never opened the upstream socket"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    gateway.server.sigterm().unwrap();
    // The session ends: a close frame, an error or the end of the stream, within the grace.
    let ended = tokio::time::timeout(WORST_SHUTDOWN, async {
        loop {
            match socket.next().await {
                None
                | Some(Err(_))
                | Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_))) => {
                    return;
                }
                Some(Ok(_)) => {}
            }
        }
    })
    .await;
    assert!(
        ended.is_ok(),
        "the session was still open after the worst shutdown time"
    );
    let exit = gateway.server.wait_exit(WORST_SHUTDOWN).await.unwrap();
    assert_eq!(exit.code(), Some(0), "{}", gateway.server.output_text());
    let open = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM billing_operations WHERE state IN ('reserved', 'dispatched')"#
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap();
    assert_eq!(open, 0, "an operation of the session was left open");
}
