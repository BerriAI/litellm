//! Rolling release of the connection classes that outlive one request (design §13 "长连接与发布"),
//! on the same rig as `rolling`: instances over one PostgreSQL and one Redis, each replaced in
//! turn with SIGTERM while another keeps serving.
//!
//! - A realtime session open when its instance is signalled is ended, the process leaves within
//!   the worst shutdown time, the turn that had settled stays settled once and no operation is
//!   left open. The upstream is the local WebSocket server of the passthrough cases; its frames
//!   are the documented `response.created` and `response.done` shapes (doc example, not
//!   recorded; real bytes are `e2e::p4_realtime_live`).
//! - An MCP streamable session resumes on another instance with `Last-Event-ID`: no event id
//!   repeats and the session is served by every replacement afterwards. The assertions on ids are
//!   those of `infra_mcp::fault_injection`.
//! - An async job (an OpenAI video) created before the instances are rolled is polled and
//!   finalized by the instance that survives the roll, and its settlement happens once. The
//!   provider is a local HTTP server that answers the two video routes (D2: a protocol peer that
//!   imitates no provider's pricing or usage beyond the `seconds` field the adapter reads).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::extract::{Path, State};
use axum::http::header;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use futures_util::StreamExt;
use litellm_domain::ids::OrgId;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::revision::bump;
use litellm_ports::config::ConfigScope;
use litellm_test_suite::mcp_client::{McpSession, McpTestClient, Opened, Transport};
use litellm_test_suite::server::ServerProcess;
use litellm_test_suite::sql_checks::backlog;
use serde_json::{Value, json};
use serial_test::serial;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

use super::rolling::WORST_SHUTDOWN;
use super::support::{call, ledger_totals};
use crate::app::passthrough::ws::WsUpstream;
use crate::infra_mcp::fault_injection::{
    VERSION, assert_replay_has_no_duplicates, ids_until_quiet, list_tools_on, open_standalone,
    resume_until_served,
};
use crate::server::p3_wiring::{DEFAULT_UPSTREAM_MODEL, Gateway, UPSTREAM_KEY, Upstream};
use crate::server::{STARTUP, set};

const SETTLE_WAIT: Duration = Duration::from_secs(30);
/// The job poller claims every 5 s; a pause of more than one claim shows a second finalization.
const QUIET_AFTER_FINISH: Duration = Duration::from_secs(8);
const VIDEO_ID: &str = "video_rolling_drill";

/// A seed with the group `chat-main` served by an OpenAI deployment at `base`.
fn openai_seed(base: &str, model: &str) -> String {
    format!(
        r#"
[[credentials]]
name = "openai-main"
kind = "api_key"
payload = {{ api_key = "{UPSTREAM_KEY}" }}

[[model_groups]]
name = "chat-main"

[[deployments]]
model_group = "chat-main"
provider = "openai"
endpoint = {{ kind = "url", base_url = "{base}" }}
upstream_model = "{model}"
credential = "openai-main"
"#
    )
}

/// Commits the configuration change `tx` holds, bumps `scope` and waits until the server has
/// reloaded after it.
pub(super) async fn publish_config_change(
    gateway: &Gateway,
    mut tx: sqlx::Transaction<'_, sqlx::Postgres>,
    scope: &ConfigScope,
) {
    let reloaded = |line: &Value| -> Option<u64> {
        matches!(
            line["message"].as_str(),
            Some("configuration fully reloaded" | "organization configuration reloaded")
        )
        .then(|| line["fields"]["generation"].as_u64())
        .flatten()
    };
    let seen = gateway
        .server
        .log_lines()
        .iter()
        .filter_map(reloaded)
        .max()
        .unwrap_or(0);
    bump(&mut tx, scope).await.unwrap();
    tx.commit().await.unwrap();
    gateway
        .server
        .wait_for_log(|line| reloaded(line).is_some_and(|g| g > seen), SETTLE_WAIT)
        .await
        .unwrap();
}

fn allow_mcp_host(config: &mut toml::Table) {
    set(config, "mcp.allowed_hosts", vec!["127.0.0.1"].into());
}

pub(super) async fn exits_cleanly(server: &mut ServerProcess) {
    server.sigterm().unwrap();
    let exit = server.wait_exit(WORST_SHUTDOWN).await.unwrap();
    assert_eq!(exit.code(), Some(0), "{}", server.output_text());
}

pub(super) async fn open_operations(gateway: &Gateway) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM billing_operations WHERE state IN ('reserved', 'dispatched')"#
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap()
}

/// Waits until the ledger holds `expected` spend events, and returns when it does.
async fn wait_for_spend_events(gateway: &Gateway, expected: i64) {
    let deadline = Instant::now() + SETTLE_WAIT;
    loop {
        let settled = ledger_totals(gateway.pool()).await.spend_events;
        if settled == expected {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{settled} spend events, expected {expected}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// A realtime session (design 13, 8.18.5.4): one turn settles, then the instance is signalled.
/// The client's socket ends, the process leaves within the worst shutdown time, the turn is
/// settled once on its usage, the window armed for the next turn settles at zero, and no operation
/// is reserved or dispatched afterwards.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rolling_restart_ends_a_realtime_session_and_settles_its_turn_once() {
    let ws = WsUpstream::start().await;
    let mut gateway = Gateway::open_seeded_configured(
        "e2e_drills_rolling_realtime",
        &openai_seed(&format!("{}/v1", ws.http_url()), "gpt-realtime"),
        None,
        |_, _| {},
    )
    .await;
    // A realtime window is bounded by the session's output cap, and a deployment without one is
    // refused under every scope (user ruling 2026-12-04); the seed format has no deployment
    // params, so the cap is written and published before the session opens.
    let mut tx = gateway.pool().begin().await.unwrap();
    sqlx::query!(
        r#"UPDATE deployments SET params = params || '{"max_response_output_tokens": 4096}'::jsonb"#
    )
    .execute(&mut *tx)
    .await
    .unwrap();
    publish_config_change(&gateway, tx, &ConfigScope::Global).await;
    let key = gateway.key().to_owned();

    let mut request = format!(
        "ws://127.0.0.1:{}/v1/realtime?model=chat-main",
        gateway.port()
    )
    .into_client_request()
    .unwrap();
    request
        .headers_mut()
        .insert("authorization", format!("Bearer {key}").parse().unwrap());
    let (mut socket, _) = tokio_tungstenite::connect_async(request).await.unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while ws.connections() == 0 {
        if Instant::now() >= deadline {
            let first = tokio::time::timeout(Duration::from_secs(2), socket.next()).await;
            panic!(
                "the gateway never opened the upstream socket; the client received {first:?}; the gateway wrote:\n{}",
                gateway.server.output_text()
            );
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    ws.send_json(&json!({
        "type": "response.created",
        "response": {"id": "resp_1", "status": "in_progress"}
    }))
    .await;
    ws.send_json(&json!({
        "type": "response.done",
        "response": {"id": "resp_1", "status": "completed", "usage": {
            "total_tokens": 120, "input_tokens": 100, "output_tokens": 20,
            "input_token_details": {"text_tokens": 100, "audio_tokens": 0},
            "output_token_details": {"text_tokens": 20, "audio_tokens": 0},
        }}
    }))
    .await;
    let turn = tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            let message = socket
                .next()
                .await
                .expect("the session ended early")
                .unwrap();
            if message
                .to_text()
                .is_ok_and(|text| text.contains("response.done"))
            {
                return;
            }
        }
    })
    .await;
    assert!(turn.is_ok(), "the client never received response.done");
    wait_for_spend_events(&gateway, 1).await;

    gateway.server.sigterm().unwrap();
    let ended = tokio::time::timeout(WORST_SHUTDOWN, async {
        loop {
            match socket.next().await {
                None | Some(Err(_)) => return,
                Some(Ok(message)) if message.is_close() => return,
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

    assert_eq!(
        open_operations(&gateway).await,
        0,
        "an operation of the session was left open"
    );
    let totals = ledger_totals(gateway.pool()).await;
    // §8.18.5.4: the turn's window settles on its usage, and the window armed for the next turn,
    // unused when the instance closes the upstream, settles at zero as not invoked (§8.7.1).
    let events: Vec<(i64, Option<String>, bool, Option<String>)> = sqlx::query!(
        r#"SELECT part_index, settlement_basis, cost, evidence->>'finding' AS finding
             FROM spend_events ORDER BY part_index"#
    )
    .fetch_all(gateway.pool())
    .await
    .unwrap()
    .into_iter()
    .map(|row| {
        (
            row.part_index,
            row.settlement_basis,
            row.cost > rust_decimal::Decimal::ZERO,
            row.finding,
        )
    })
    .collect();
    assert_eq!(
        events,
        vec![
            (
                0,
                Some("authoritative".to_owned()),
                true,
                Some("usage_reported".to_owned())
            ),
            (
                1,
                Some("proven_zero".to_owned()),
                false,
                Some("no_billing_event".to_owned())
            ),
        ],
        "the turn settles once on its usage and the unused next window at zero"
    );
    assert_eq!(totals.spend_events, 2);
    assert_eq!(totals.reserved, rust_decimal::Decimal::ZERO);
    let counts = backlog(gateway.pool()).await.unwrap();
    assert_eq!((counts.uncertain, counts.old_non_terminal), (0, 0));
}

/// Opens a stateful streamable session of `key` on `server`. The scope grant of the key is read
/// through the auth cache, so a refusal is retried until the cache has seen it.
async fn open_mcp_session(server: &ServerProcess, key: &str) -> McpSession {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let client = McpTestClient::new(&server.base_url())
            .unwrap()
            .with_token(key);
        match McpSession::open(
            client,
            Transport::StatefulStreamable,
            VERSION,
            "/mcp",
            json!({}),
        )
        .await
        .unwrap()
        {
            Opened::Ready(session) => return *session,
            Opened::Refused(reply) => {
                assert!(
                    Instant::now() < deadline,
                    "the session was refused: {} {}",
                    reply.status,
                    reply.body
                );
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
        }
    }
}

fn mcp_client(server: &ServerProcess, key: &str) -> McpTestClient {
    McpTestClient::new(&server.base_url())
        .unwrap()
        .with_token(key)
}

/// An MCP session (design 13): the instance that owns the standalone stream is signalled, the
/// stream ends with a `retry`, and the same client resumes on the other instance with its last
/// event id and no event id repeats. A replacement then serves the session, and so does the last
/// instance after the second one has left.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rolling_restart_resumes_an_mcp_stream_on_another_instance_without_duplicates() {
    let upstream = Upstream::start(Duration::ZERO).await;
    let mut gateway = Gateway::open_configured(
        "e2e_drills_rolling_mcp",
        &upstream.base,
        DEFAULT_UPSTREAM_MODEL,
        None,
        |_, config| allow_mcp_host(config),
    )
    .await;
    let key = gateway.key().to_owned();
    // The gateway already authenticated the key while it came up and holds it with its old
    // scopes; the grant is published the way the product publishes it, an organization
    // invalidation committed with the write, and applied before the session is opened.
    let mut tx = gateway.pool().begin().await.unwrap();
    sqlx::query!(
        "UPDATE api_keys SET scopes = ARRAY['inference', 'mcp']::text[] WHERE id = $1",
        to_uuid(gateway.ids().key)
    )
    .execute(&mut *tx)
    .await
    .unwrap();
    publish_config_change(
        &gateway,
        tx,
        &ConfigScope::Org(OrgId::new(gateway.ids().org)),
    )
    .await;
    let mut second = gateway.spawn_peer("e2e_drills_rolling_mcp_second", allow_mcp_host);
    second.wait_ready(STARTUP).await.unwrap();
    gateway.wait_for_group(&second).await;

    let session = open_mcp_session(&gateway.server, &key).await;
    let sid = session.session_id().unwrap().to_owned();
    let (mut owned, first) = open_standalone(&mcp_client(&gateway.server, &key), &sid).await;
    let last_id = first.id.clone().unwrap();

    gateway.server.sigterm().unwrap();
    let rest = owned.drain(Duration::from_secs(30)).await;
    assert!(
        first.retry.is_some() || rest.iter().any(|event| event.retry.is_some()),
        "the draining owner never wrote a retry: {first:?} {rest:?}"
    );
    let exit = gateway.server.wait_exit(WORST_SHUTDOWN).await.unwrap();
    assert_eq!(exit.code(), Some(0), "{}", gateway.server.output_text());

    let (mut resumed, statuses) = resume_until_served(
        &mcp_client(&second, &key),
        &sid,
        &last_id,
        Duration::from_secs(30),
    )
    .await;
    assert_eq!(statuses.last(), Some(&200));
    let ids = ids_until_quiet(&mut resumed, Duration::from_secs(3)).await;
    assert_replay_has_no_duplicates(&ids, &last_id, "resume after the roll");
    list_tools_on(
        &mcp_client(&second, &key),
        &sid,
        "the session on the second instance",
    )
    .await;

    let replacement = gateway.spawn_peer("e2e_drills_rolling_mcp_replacement", allow_mcp_host);
    replacement.wait_ready(STARTUP).await.unwrap();
    list_tools_on(
        &mcp_client(&replacement, &key),
        &sid,
        "the session on the replacement",
    )
    .await;
    drop(resumed);
    exits_cleanly(&mut second).await;
    list_tools_on(
        &mcp_client(&replacement, &key),
        &sid,
        "the session on the replacement after the second instance left",
    )
    .await;
    let output = replacement.output_text();
    assert!(
        !output.contains(&key) && !output.contains(&sid),
        "the replacement logged a credential or a whole session id"
    );
}

#[derive(Default)]
struct VideoState {
    submitted: AtomicUsize,
    polls: AtomicUsize,
    completed: AtomicBool,
}

/// The two OpenAI video routes the adapter calls: `POST /v1/videos` and `GET /v1/videos/{id}`.
struct VideoUpstream {
    base: String,
    state: Arc<VideoState>,
    task: JoinHandle<()>,
}

fn video_reply(status: &str) -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "application/json")],
        json!({
            "id": VIDEO_ID, "object": "video", "status": status, "model": "sora-2",
            "seconds": "4", "size": "1280x720",
        })
        .to_string(),
    )
}

async fn submit_video(State(state): State<Arc<VideoState>>) -> impl IntoResponse {
    state.submitted.fetch_add(1, Ordering::SeqCst);
    video_reply("queued")
}

async fn poll_video(
    State(state): State<Arc<VideoState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    assert_eq!(id, VIDEO_ID);
    state.polls.fetch_add(1, Ordering::SeqCst);
    video_reply(if state.completed.load(Ordering::SeqCst) {
        "completed"
    } else {
        "in_progress"
    })
}

impl VideoUpstream {
    async fn start() -> VideoUpstream {
        let state = Arc::new(VideoState::default());
        let app = Router::new()
            .route("/v1/videos", post(submit_video))
            .route("/v1/videos/{id}", get(poll_video))
            .with_state(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        VideoUpstream {
            base: format!("http://{addr}/v1"),
            state,
            task,
        }
    }
}

impl Drop for VideoUpstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn job_state(gateway: &Gateway) -> String {
    sqlx::query_scalar!("SELECT state FROM async_jobs")
        .fetch_one(gateway.pool())
        .await
        .unwrap()
}

/// An async job (design 13, 8.18.6): created on the first instance, still running while both
/// original instances are replaced, then polled to completion by the replacement. It finishes
/// once: one settlement, and nothing more happens after the finish.
#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn rolling_restart_keeps_an_async_job_and_finishes_it_once() {
    let video = VideoUpstream::start().await;
    let mut gateway = Gateway::open_seeded_configured(
        "e2e_drills_rolling_job",
        &openai_seed(&video.base, "sora-2"),
        None,
        |_, _| {},
    )
    .await;
    // A video deployment declares how a failed job is billed and has no default (design §8.18.3
    // D); the seed format has no deployment params, so the declaration is written and published
    // before the second instance starts.
    let mut tx = gateway.pool().begin().await.unwrap();
    sqlx::query!(
        r#"UPDATE deployments SET params = params || '{"failed_job_billing": "charged"}'::jsonb"#
    )
    .execute(&mut *tx)
    .await
    .unwrap();
    publish_config_change(&gateway, tx, &ConfigScope::Global).await;
    let key = gateway.key().to_owned();
    let mut second = gateway.spawn_peer("e2e_drills_rolling_job_second", |_| {});
    second.wait_ready(STARTUP).await.unwrap();
    gateway.wait_for_group(&second).await;

    let (status, _, body) = call(
        gateway.port(),
        &key,
        "/v1/videos",
        r#"{"model":"chat-main","prompt":"a cat","seconds":"4","size":"1280x720"}"#,
    )
    .await;
    assert_eq!(
        status,
        200,
        "{body}; the gateway wrote:\n{}",
        gateway.server.output_text()
    );
    assert_eq!(video.state.submitted.load(Ordering::SeqCst), 1);
    assert_eq!(job_state(&gateway).await, "running");
    // The first poll is 30 s away; hold it further off so that no instance polls during the roll.
    sqlx::query!(
        "UPDATE async_jobs SET next_poll_at = now() + interval '1 hour', poll_lease_until = NULL"
    )
    .execute(gateway.pool())
    .await
    .unwrap();

    exits_cleanly(&mut gateway.server).await;
    let replacement = gateway.spawn_peer("e2e_drills_rolling_job_replacement", |_| {});
    replacement.wait_ready(STARTUP).await.unwrap();
    gateway.wait_for_group(&replacement).await;
    exits_cleanly(&mut second).await;
    assert_eq!(job_state(&gateway).await, "running");
    assert_eq!(
        video.state.polls.load(Ordering::SeqCst),
        0,
        "the job was polled during the roll"
    );

    video.state.completed.store(true, Ordering::SeqCst);
    sqlx::query!(
        "UPDATE async_jobs SET next_poll_at = now() - interval '1 second', poll_lease_until = NULL"
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    let deadline = Instant::now() + SETTLE_WAIT;
    while job_state(&gateway).await != "finished" {
        assert!(
            Instant::now() < deadline,
            "the replacement never finished the job: {}",
            replacement.output_text()
        );
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    let polls = video.state.polls.load(Ordering::SeqCst);
    assert!(polls >= 1, "the provider was never polled");

    tokio::time::sleep(QUIET_AFTER_FINISH).await;
    assert_eq!(
        video.state.polls.load(Ordering::SeqCst),
        polls,
        "a finished job was polled again"
    );
    let totals = ledger_totals(gateway.pool()).await;
    assert_eq!((totals.spend_events, totals.operations), (1, 1));
    assert_eq!(totals.reserved, rust_decimal::Decimal::ZERO);
    assert_eq!(open_operations(&gateway).await, 0);
    let counts = backlog(gateway.pool()).await.unwrap();
    assert_eq!((counts.uncertain, counts.old_non_terminal), (0, 0));
}
