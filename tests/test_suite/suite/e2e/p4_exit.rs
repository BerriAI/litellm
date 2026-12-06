//! P4 exit cases through the gateway process (plan Task 28). Every case runs the real server
//! binary over real PostgreSQL and Redis.
//!
//! The chat cases use the local OpenAI-compatible endpoint of `p3_wiring` (D2 narrow exception,
//! plan E-T21-1: its numbers drive this repository's settlement arithmetic and imitate no
//! provider's bytes); a Responses call reaches it through the chat bridge (design §7.5.3 B5).
//!
//! The realtime, async job, managed file and failed Responses cases need an OpenAI deployment.
//! Their upstream is a local protocol peer, as in `e2e::drills::rolling_sessions`: the WebSocket
//! server of the passthrough cases and [`OpenAiPeer`], which answers the routes the OpenAI adapter
//! calls with the documented shapes (https://platform.openai.com/docs/api-reference, files,
//! batches, responses and realtime server events, doc example, not recorded). The usage numbers
//! they carry are chosen by each case to check this repository's settlement arithmetic; the real
//! provider bytes stay live debt in `e2e::p4_realtime_live`, `e2e::p4_batches_live`,
//! `e2e::p4_openai_live` and `e2e::p4_responses_live`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use futures_util::StreamExt;
use litellm_app::session::SessionConfig;
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::CatalogVersionId;
use litellm_domain::keys::parse_key;
use litellm_domain::limits::{Budget, BudgetPeriod, LimitPolicy};
use litellm_domain::money::Money;
use litellm_domain::session::turn_bound::{TurnCtx, bound};
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::ids::to_uuid;
use litellm_test_suite::server::ServerProcess;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use ulid::Ulid;

use crate::app::passthrough::ws::WsUpstream;
use crate::server::p3_wiring::{
    Gateway, Live, Reply, Setup, UPSTREAM_KEY, Upstream, post_request, send, test_key,
};
use crate::server::p4_wiring::StallingUpstream;
use crate::server::{STARTUP, set};

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn legacy_response_id_is_404() {
    let live = Live::open("e2e_p4_legacy_id", Setup::default()).await;
    let get = |id: &str| {
        format!(
            "GET /v1/responses/{id} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {}\r\n\r\n",
            live.gateway.key()
        )
    };
    let legacy = send(live.server.port(), &get("resp_abc123")).await;
    let unknown = send(live.server.port(), &get("resp_01ARZ3NDEKTSV4RRFFQ69G5FAV")).await;
    assert_eq!(legacy.status, 404, "{}", legacy.body);
    assert_eq!(unknown.status, 404, "{}", unknown.body);
    assert_eq!(
        legacy.json(),
        unknown.json(),
        "a legacy id and an unknown id answer alike"
    );
}

const GROUP: &str = "chat-main";
/// A real catalog row with batch prices and the Responses and files families.
const OPENAI_MODEL: &str = "gpt-4o-mini";
/// A real catalog row billed by the token on the realtime wire.
const REALTIME_MODEL: &str = "gpt-realtime";
const REALTIME_OUTPUT_CAP: u32 = 4096;
/// `[realtime] max_turn_window_minutes`, written into the configuration of the realtime case so
/// the bound computed here and the gateway's agree.
const REALTIME_TURN_WINDOW_MINUTES: u64 = 5;
const PEER_BATCH: &str = "batch_peer_1";
const PEER_OUTPUT_FILE: &str = "file-peer-output";
/// How long the stalled poll of the stale-poller case holds its answer back.
const STALLED_POLL: Duration = Duration::from_secs(8);
/// Lease recovery and the compensation pass run on intervals of a minute or more.
const RECOVERY_WAIT: Duration = Duration::from_secs(150);

/// A seed with the group `chat-main` served by one OpenAI deployment per base URL.
fn openai_seed(bases: &[String], upstream_model: &str) -> String {
    let mut seed = format!(
        r#"
[[credentials]]
name = "openai-main"
kind = "api_key"
payload = {{ api_key = "{UPSTREAM_KEY}" }}

[[model_groups]]
name = "{GROUP}"
"#
    );
    for base in bases {
        seed.push_str(&format!(
            r#"
[[deployments]]
model_group = "{GROUP}"
provider = "openai"
endpoint = {{ kind = "url", base_url = "{base}" }}
upstream_model = "{upstream_model}"
credential = "openai-main"
"#
        ));
    }
    seed
}

/// Merges `params` into every deployment's parameters, publishes the global change and waits until
/// the server has reloaded after it (the seed format has no deployment parameters).
async fn merge_deployment_params(gateway: &Gateway, params: Value) {
    let reloaded = |line: &Value| -> Option<u64> {
        (line["message"] == "configuration fully reloaded")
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
    sqlx::query!(
        "UPDATE deployments SET params = params || $1::jsonb",
        params
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    gateway.publish_global_config().await;
    gateway
        .server
        .wait_for_log(
            |line| reloaded(line).is_some_and(|generation| generation > seen),
            Duration::from_secs(30),
        )
        .await
        .unwrap();
}

fn hard_budget(limit: Money) -> LimitPolicy {
    LimitPolicy {
        budget: Some(Budget {
            hard_limit: Some(limit),
            soft_limit: None,
            period: BudgetPeriod::Month,
        }),
        ..LimitPolicy::default()
    }
}

/// Waits until any of `servers` has logged `event`.
async fn wait_logged(servers: &[&ServerProcess], event: &str, within: Duration) {
    let deadline = Instant::now() + within;
    while !servers.iter().any(|server| {
        server
            .log_lines()
            .iter()
            .any(|line| line["fields"]["event"] == event)
    }) {
        assert!(
            Instant::now() < deadline,
            "no instance logged {event} within {within:?}:\n{}",
            servers
                .iter()
                .map(|server| server.output_text())
                .collect::<Vec<_>>()
                .join("\n---\n")
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// What the local OpenAI peer was asked and what it answers next.
#[derive(Default)]
struct PeerState {
    uploads: AtomicUsize,
    refuse_uploads: AtomicBool,
    deletes: AtomicUsize,
    refuse_deletes: AtomicBool,
    responses: AtomicUsize,
    submitted: AtomicUsize,
    polls: AtomicUsize,
    stall_next_poll: AtomicBool,
    stalled: AtomicUsize,
    cancels: AtomicUsize,
    /// The batch status the next poll reports and its output file.
    batch: Mutex<(String, Option<String>)>,
}

/// A local HTTP server for the OpenAI routes the adapter calls for files, batches and Responses:
/// a protocol peer (D2) whose answers are the documented shapes, with the usage numbers the cases
/// choose.
struct OpenAiPeer {
    base: String,
    state: Arc<PeerState>,
    task: JoinHandle<()>,
}

fn peer_json(status: StatusCode, body: &Value) -> axum::response::Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

fn peer_server_error() -> axum::response::Response {
    peer_json(
        StatusCode::INTERNAL_SERVER_ERROR,
        &json!({"error": {"message": "The server had an error while processing your request.",
                          "type": "server_error", "param": null, "code": null}}),
    )
}

async fn peer_upload(State(state): State<Arc<PeerState>>, body: Bytes) -> axum::response::Response {
    let n = state.uploads.fetch_add(1, Ordering::SeqCst) + 1;
    if state.refuse_uploads.load(Ordering::SeqCst) {
        return peer_server_error();
    }
    peer_json(
        StatusCode::OK,
        &json!({"id": format!("file-peer{n}"), "object": "file", "bytes": body.len(),
                "created_at": 1_700_000_000, "filename": "upload", "purpose": "batch",
                "status": "processed"}),
    )
}

async fn peer_delete(
    State(state): State<Arc<PeerState>>,
    Path(id): Path<String>,
) -> axum::response::Response {
    state.deletes.fetch_add(1, Ordering::SeqCst);
    if state.refuse_deletes.load(Ordering::SeqCst) {
        return peer_server_error();
    }
    peer_json(
        StatusCode::OK,
        &json!({"id": id, "object": "file", "deleted": true}),
    )
}

/// The output file of the batch: one answered row in the shape of the Batch API's output file.
async fn peer_content() -> axum::response::Response {
    let row = json!({
        "id": "batch_req_1", "custom_id": "request-1", "error": null,
        "response": {"status_code": 200, "request_id": "req_1", "body": {
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1_700_000_000,
            "model": OPENAI_MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}}}
    });
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/jsonl")],
        format!("{row}\n"),
    )
        .into_response()
}

fn batch_body(status: &str, output: Option<&str>) -> Value {
    json!({"id": PEER_BATCH, "object": "batch", "endpoint": "/v1/chat/completions",
           "input_file_id": "file-peer1", "completion_window": "24h", "status": status,
           "output_file_id": output, "error_file_id": null, "created_at": 1_700_000_000,
           "request_counts": {"total": 2, "completed": 0, "failed": 0}})
}

async fn peer_submit(State(state): State<Arc<PeerState>>) -> axum::response::Response {
    state.submitted.fetch_add(1, Ordering::SeqCst);
    peer_json(StatusCode::OK, &batch_body("validating", None))
}

/// A poll answers the current status; a stalled poll holds its answer back and then reports
/// `finalizing`, so a write of it shows in the job's provider status.
async fn peer_poll(State(state): State<Arc<PeerState>>) -> axum::response::Response {
    state.polls.fetch_add(1, Ordering::SeqCst);
    if state.stall_next_poll.swap(false, Ordering::SeqCst) {
        state.stalled.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(STALLED_POLL).await;
        return peer_json(StatusCode::OK, &batch_body("finalizing", None));
    }
    let (status, output) = state
        .batch
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    peer_json(StatusCode::OK, &batch_body(&status, output.as_deref()))
}

async fn peer_cancel(State(state): State<Arc<PeerState>>) -> axum::response::Response {
    state.cancels.fetch_add(1, Ordering::SeqCst);
    state.batch.lock().unwrap_or_else(PoisonError::into_inner).0 = "cancelling".to_owned();
    peer_json(StatusCode::OK, &batch_body("cancelling", None))
}

/// A Responses answer that ended `failed`, in the shape of the documented Response object.
async fn peer_responses(State(state): State<Arc<PeerState>>) -> axum::response::Response {
    state.responses.fetch_add(1, Ordering::SeqCst);
    peer_json(
        StatusCode::OK,
        &json!({
            "id": "resp_peer_failed", "object": "response", "created_at": 1_741_476_542,
            "status": "failed",
            "error": {"code": "server_error", "message": "The model failed to generate a response."},
            "incomplete_details": null, "instructions": null, "max_output_tokens": null,
            "model": OPENAI_MODEL, "output": [], "parallel_tool_calls": true,
            "previous_response_id": null, "store": false, "temperature": 1.0,
            "text": {"format": {"type": "text"}}, "tool_choice": "auto", "tools": [],
            "top_p": 1.0, "truncation": "disabled", "metadata": {},
            "usage": {"input_tokens": 12, "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0},
                      "total_tokens": 12}
        }),
    )
}

impl OpenAiPeer {
    async fn start() -> OpenAiPeer {
        let state = Arc::new(PeerState::default());
        state.batch.lock().unwrap_or_else(PoisonError::into_inner).0 = "in_progress".to_owned();
        let app = Router::new()
            .route("/v1/files", post(peer_upload))
            .route("/v1/files/{id}", axum::routing::delete(peer_delete))
            .route("/v1/files/{id}/content", get(peer_content))
            .route("/v1/batches", post(peer_submit))
            .route("/v1/batches/{id}", get(peer_poll))
            .route("/v1/batches/{id}/cancel", post(peer_cancel))
            .route("/v1/responses", post(peer_responses))
            .with_state(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        OpenAiPeer {
            base: format!("http://{addr}/v1"),
            state,
            task,
        }
    }

    fn count(counter: &AtomicUsize) -> usize {
        counter.load(Ordering::SeqCst)
    }

    /// The next polls report `status` with `output` as the batch's output file.
    fn report(&self, status: &str, output: Option<&str>) {
        *self
            .state
            .batch
            .lock()
            .unwrap_or_else(PoisonError::into_inner) =
            (status.to_owned(), output.map(str::to_owned));
    }
}

impl Drop for OpenAiPeer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// A multipart `POST /v1/files` of one file for the group `chat-main`.
async fn upload(port: u16, key: &str, purpose: &str, file: (&str, &str, &str)) -> Reply {
    let (filename, content_type, content) = file;
    let boundary = "p4exitboundary";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\n{purpose}\r\n\
         --{boundary}\r\nContent-Disposition: form-data; name=\"target_model_names\"\r\n\r\n{GROUP}\r\n\
         --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n\
         Content-Type: {content_type}\r\n\r\n{content}\r\n--{boundary}--\r\n"
    );
    send(
        port,
        &format!(
            "POST /v1/files HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\
             Authorization: Bearer {key}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        ),
    )
    .await
}

/// The bound of one realtime window of the catalog row under the case's configuration, priced
/// by the rule the session engine applies (design §8.18.5.3).
fn realtime_window_bound() -> Money {
    let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    let entry = doc.entry(REALTIME_MODEL).unwrap();
    let price = PriceVersion {
        catalog: CatalogVersionId::new(Ulid::new()),
        overrides: OverridesRevision(0),
    };
    bound(
        &TurnCtx {
            prices: &entry.lowered.prices,
            adjustments: &entry.lowered.adjustments,
            at: jiff::Timestamp::now(),
            context_tokens: entry.capabilities.max_input_tokens,
            max_turn_window: Duration::from_secs(REALTIME_TURN_WINDOW_MINUTES * 60),
            audio_tokens_per_second: SessionConfig::default().audio_tokens_per_second,
            max_output_tokens: Some(u64::from(REALTIME_OUTPUT_CAP)),
            transcription: false,
            injected_audio_seconds: 0,
        },
        &price,
    )
    .unwrap()
    .amount
}

type RealtimeClient =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<TcpStream>>;

async fn realtime_client(port: u16, key: &str) -> RealtimeClient {
    let mut request = format!("ws://127.0.0.1:{port}/v1/realtime?model={GROUP}")
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert("authorization", format!("Bearer {key}").parse().unwrap());
    let (socket, _) = tokio_tungstenite::connect_async(request).await.unwrap();
    socket
}

/// Waits until the gateway has opened `connections` upstream sockets in all.
async fn wait_for_upstream(ws: &WsUpstream, connections: usize, gateway: &Gateway) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while ws.connections() < connections {
        assert!(
            Instant::now() < deadline,
            "the gateway never opened upstream socket {connections}:\n{}",
            gateway.server.output_text()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// The `n`th frame (from 0) the upstream received from the gateway, as JSON.
async fn upstream_frame(ws: &WsUpstream, n: usize) -> Value {
    let frames: Vec<Message> = ws.received_at_least(n + 1).await;
    serde_json::from_str(frames[n].to_text().unwrap()).unwrap()
}

/// The next client event of type `kind`, the others skipped; the session must not end first.
async fn next_event(socket: &mut RealtimeClient, kind: &str) -> Value {
    let found = tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            let message = socket
                .next()
                .await
                .unwrap_or_else(|| panic!("the session ended before {kind}"))
                .unwrap();
            let Ok(text) = message.to_text() else {
                continue;
            };
            let Ok(event) = serde_json::from_str::<Value>(text) else {
                continue;
            };
            if event["type"] == kind {
                return event;
            }
        }
    })
    .await;
    found.unwrap_or_else(|_| panic!("no {kind} event within 20 s"))
}

/// Whether the session's socket ends within ten seconds.
async fn session_ends(socket: &mut RealtimeClient) -> bool {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            match socket.next().await {
                None | Some(Err(_)) => return,
                Some(Ok(message)) if message.is_close() => return,
                Some(Ok(_)) => {}
            }
        }
    })
    .await
    .is_ok()
}

fn audio_committed(item: &str) -> Value {
    json!({"type": "input_audio_buffer.committed", "event_id": format!("event_{item}"),
           "previous_item_id": null, "item_id": item})
}

fn turn_created(id: &str) -> Value {
    json!({"type": "response.created", "response": {"id": id, "status": "in_progress"}})
}

fn turn_done(id: &str, input: u64, output: u64) -> Value {
    json!({
        "type": "response.done",
        "response": {"id": id, "status": "completed", "usage": {
            "total_tokens": input + output, "input_tokens": input, "output_tokens": output,
            "input_token_details": {"text_tokens": input, "audio_tokens": 0},
            "output_token_details": {"text_tokens": output, "audio_tokens": 0},
        }}
    })
}

#[derive(Debug)]
struct TurnWindow {
    part: i64,
    state: String,
    basis: Option<String>,
    bound: Decimal,
}

/// The ledger operations of `key`, one per realtime window, in window order.
async fn turn_windows(gateway: &Gateway, key: Ulid) -> Vec<TurnWindow> {
    sqlx::query!(
        "SELECT part_index, state, settlement_basis, upper_bound FROM billing_operations
          WHERE key_id = $1 ORDER BY part_index",
        to_uuid(key)
    )
    .fetch_all(gateway.pool())
    .await
    .unwrap()
    .into_iter()
    .map(|row| TurnWindow {
        part: row.part_index,
        state: row.state,
        basis: row.settlement_basis,
        bound: row.upper_bound,
    })
    .collect()
}

/// The first reading of the windows of `key` that `done` accepts.
async fn turn_windows_until(
    gateway: &Gateway,
    key: Ulid,
    within: Duration,
    done: impl Fn(&[TurnWindow]) -> bool,
) -> Vec<TurnWindow> {
    let deadline = Instant::now() + within;
    loop {
        let windows = turn_windows(gateway, key).await;
        if done(&windows) {
            return windows;
        }
        assert!(
            Instant::now() < deadline,
            "the windows are {windows:?} after {within:?}:\n{}",
            gateway.server.output_text()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

fn window_view(windows: &[TurnWindow]) -> Vec<(i64, &str, Option<&str>)> {
    windows
        .iter()
        .map(|w| (w.part, w.state.as_str(), w.basis.as_deref()))
        .collect()
}

/// Design §11 (a realtime session with server VAD auto-reply, a hard budget used up at turn N
/// and kill -9 during a turn) and §8.18.5:
///
/// - window 0 is admitted and dispatched before the upstream socket opens, and each window is
///   armed by the transaction that settles the one before, so a turn the upstream starts on its
///   own already has a committed intent;
/// - the gateway disables the upstream's auto-reply and starts each response itself when the
///   upstream commits the input;
/// - the key's hard budget holds one window and a hundredth: turn 1 is small, so window 2 is armed;
///   turn 2 is large, so window 3 cannot be: turn 2 settles on its usage, the upstream is closed,
///   the client is told `insufficient_quota` and the session ends. That the upstream is closed
///   before the client is told is asserted on the event order by
///   `app::session::realtime::budget_exhaustion_closes_upstream_before_client_error`;
/// - an instance killed with SIGKILL leaves an armed window of an idle session and the window of a
///   turn in progress dispatched; once their leases lapse another instance moves both to
///   uncertain, never to settled.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn realtime_turn_billing_matrix() {
    let ws = WsUpstream::start().await;
    let one_window = realtime_window_bound();
    let budget = one_window
        .checked_add(Money::new(one_window.amount() / Decimal::from(100)))
        .unwrap();
    let mut gateway = Gateway::open_seeded_configured(
        "e2e_p4_realtime_matrix",
        &openai_seed(&[format!("{}/v1", ws.http_url())], REALTIME_MODEL),
        Some(hard_budget(budget)),
        |_, config| {
            set(
                config,
                "realtime.max_turn_window_minutes",
                toml::Value::Integer(i64::try_from(REALTIME_TURN_WINDOW_MINUTES).unwrap()),
            );
        },
    )
    .await;
    merge_deployment_params(
        &gateway,
        json!({"max_response_output_tokens": REALTIME_OUTPUT_CAP}),
    )
    .await;
    let key = gateway.key().to_owned();
    let key_id = gateway.ids().key;

    let mut socket = realtime_client(gateway.port(), &key).await;
    wait_for_upstream(&ws, 1, &gateway).await;
    let armed = turn_windows(&gateway, key_id).await;
    assert_eq!(
        window_view(&armed),
        vec![(0, "dispatched", None)],
        "window 0 is dispatched before the upstream socket opens"
    );
    assert_eq!(
        armed[0].bound,
        one_window.amount(),
        "the window is bounded by the catalog row, the turn window and the output cap"
    );
    let opening = upstream_frame(&ws, 0).await;
    assert_eq!(opening["type"], "session.update", "{opening}");
    assert_eq!(
        opening["session"]["turn_detection"],
        json!({"type": "server_vad", "create_response": false}),
        "the gateway turns the upstream's auto-reply off: {opening}"
    );
    assert_eq!(
        opening["session"]["max_response_output_tokens"],
        REALTIME_OUTPUT_CAP
    );

    ws.send_json(&audio_committed("item_1")).await;
    assert_eq!(
        upstream_frame(&ws, 1).await,
        json!({"type": "response.create"}),
        "server VAD committed the input and the gateway started the response"
    );
    ws.send_json(&turn_created("resp_1")).await;
    ws.send_json(&turn_done("resp_1", 100, 20)).await;
    next_event(&mut socket, "response.done").await;
    let boundary = turn_windows_until(&gateway, key_id, Duration::from_secs(20), |w| {
        w.first().is_some_and(|first| first.state == "settled")
    })
    .await;
    assert_eq!(
        window_view(&boundary),
        vec![
            (0, "settled", Some("authoritative")),
            (1, "dispatched", None)
        ],
        "window 1 is armed by the transaction that settles window 0"
    );

    ws.send_json(&audio_committed("item_2")).await;
    assert_eq!(
        upstream_frame(&ws, 2).await,
        json!({"type": "response.create"})
    );
    ws.send_json(&turn_created("resp_2")).await;
    ws.send_json(&turn_done("resp_2", 60_000, 10)).await;
    next_event(&mut socket, "response.done").await;
    let refusal = next_event(&mut socket, "error").await;
    assert_eq!(refusal["error"]["code"], "insufficient_quota", "{refusal}");
    assert!(
        ws.wait_closed().await,
        "the gateway closed the upstream of the refused session"
    );
    assert!(
        session_ends(&mut socket).await,
        "the refused session is closed"
    );
    let ended = turn_windows_until(&gateway, key_id, Duration::from_secs(20), |w| {
        w.iter().all(|window| window.state == "settled")
    })
    .await;
    assert_eq!(
        window_view(&ended),
        vec![
            (0, "settled", Some("authoritative")),
            (1, "settled", Some("authoritative")),
        ],
        "turn 2 settles on its usage and no window 2 is armed"
    );

    let idle_key = test_key();
    let busy_key = test_key();
    let mut ids = Vec::new();
    for secret in [&idle_key, &busy_key] {
        ids.push(
            insert_key(
                &gateway,
                NewKey {
                    secret,
                    owner_user: Some(gateway.ids().user),
                    service_account: None,
                    predecessor: None,
                },
            )
            .await,
        );
    }
    gateway.publish_org_config(GROUP).await;
    let _idle = realtime_client(gateway.port(), &idle_key).await;
    wait_for_upstream(&ws, 2, &gateway).await;
    assert_eq!(upstream_frame(&ws, 3).await["type"], "session.update");
    let mut busy = realtime_client(gateway.port(), &busy_key).await;
    wait_for_upstream(&ws, 3, &gateway).await;
    assert_eq!(upstream_frame(&ws, 4).await["type"], "session.update");
    ws.send_json(&audio_committed("item_3")).await;
    assert_eq!(
        upstream_frame(&ws, 5).await,
        json!({"type": "response.create"})
    );
    ws.send_json(&turn_created("resp_3")).await;
    next_event(&mut busy, "response.created").await;
    for id in &ids {
        assert_eq!(
            window_view(&turn_windows(&gateway, *id).await),
            vec![(0, "dispatched", None)],
            "each session holds its armed window"
        );
    }

    gateway.server.sigkill().unwrap();
    let crashed: Vec<uuid::Uuid> = ids.iter().copied().map(to_uuid).collect();
    sqlx::query!(
        "UPDATE billing_operations SET lease_until = now() - interval '1 minute'
          WHERE key_id = ANY($1) AND state = 'dispatched'",
        &crashed
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    let peer = gateway.spawn_peer("e2e_p4_realtime_matrix_peer", recovering);
    peer.wait_ready(STARTUP).await.unwrap();
    for id in &ids {
        let lost = turn_windows_until(&gateway, *id, RECOVERY_WAIT, |w| {
            !w.is_empty() && w.iter().all(|window| window.state == "uncertain")
        })
        .await;
        assert_eq!(
            window_view(&lost),
            vec![(0, "uncertain", None)],
            "the armed and the in-progress window are uncertain, never settled: {}",
            peer.output_text()
        );
    }
}

#[derive(Debug)]
struct JobSnapshot {
    state: String,
    provider_status: Option<String>,
    generation: i64,
    operation: String,
    basis: Option<String>,
    job_writer: String,
    operation_writer: String,
}

/// The only async job of the database and its ledger operation.
async fn job_snapshot(gateway: &Gateway) -> JobSnapshot {
    let row = sqlx::query!(
        r#"SELECT j.state AS "state!", j.provider_status AS "provider_status?",
                  j.poll_generation AS "generation!", o.state AS "operation!",
                  o.settlement_basis AS "basis?", j.xmin::text AS "job_writer!",
                  o.xmin::text AS "operation_writer!"
             FROM async_jobs j JOIN billing_operations o ON o.id = j.operation_id"#
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap();
    JobSnapshot {
        state: row.state,
        provider_status: row.provider_status,
        generation: row.generation,
        operation: row.operation,
        basis: row.basis,
        job_writer: row.job_writer,
        operation_writer: row.operation_writer,
    }
}

async fn job_snapshot_until(
    gateway: &Gateway,
    what: &str,
    within: Duration,
    done: impl Fn(&JobSnapshot) -> bool,
) -> JobSnapshot {
    let deadline = Instant::now() + within;
    loop {
        let job = job_snapshot(gateway).await;
        if done(&job) {
            return job;
        }
        assert!(
            Instant::now() < deadline,
            "{what}: the job is {job:?} after {within:?}:\n{}",
            gateway.server.output_text()
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// The budget reservations of the job's operation: state, amount, settled amount.
async fn job_reservations(gateway: &Gateway) -> Vec<(String, Decimal, Option<Decimal>)> {
    sqlx::query!(
        r#"SELECT r.state AS "state!", r.amount AS "amount!", r.settled_amount AS "settled?"
             FROM budget_reservations r JOIN async_jobs j ON j.operation_id = r.operation_id"#
    )
    .fetch_all(gateway.pool())
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.state, row.amount, row.settled))
    .collect()
}

fn holds(reservations: &[(String, Decimal, Option<Decimal>)]) -> bool {
    !reservations.is_empty() && reservations.iter().all(|(state, _, _)| state == "held")
}

/// Makes the job due for a poll now, with no poller holding it.
async fn make_job_due(gateway: &Gateway) {
    sqlx::query!(
        "UPDATE async_jobs SET next_poll_at = now() - interval '1 second', poll_lease_until = NULL"
    )
    .execute(gateway.pool())
    .await
    .unwrap();
}

fn batch_lines(count: usize) -> String {
    (0..count)
        .map(|n| {
            json!({"custom_id": format!("request-{n}"), "method": "POST",
                   "url": "/v1/chat/completions",
                   "body": {"model": GROUP, "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 16}})
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Design §11 (async jobs: create, polls by alternating instances, cancel, the deadline passed, a
/// stale poller's late write) and §8.18.6, on an OpenAI batch polled by two instances:
///
/// - the operation is `async_pending` only in the transaction that records the job
///   (`accept_async`): both rows carry that transaction's id, and the reservation is held;
/// - a poller whose lease was taken over while its provider call was slow cannot write: its
///   answer is refused by the generation fence (`job_poll_superseded`) and the newer poller's
///   status stands;
/// - a cancel reaches the provider, the job is `cancelling` and the reservation is still held;
/// - past the deadline the job is `timed_out`, the operation uncertain and the reservation held;
/// - the usage the provider reports afterwards settles the operation through `submit_evidence`
///   (authoritative), the job finishes and the reservation settles below what it held, the
///   difference released.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn async_jobs_create_poll_cancel_deadline_and_stale_poller() {
    let peer = OpenAiPeer::start().await;
    let gateway = Gateway::open_seeded_configured(
        "e2e_p4_async_jobs",
        &openai_seed(std::slice::from_ref(&peer.base), OPENAI_MODEL),
        Some(hard_budget(Money::new(Decimal::from(1000)))),
        |_, _| {},
    )
    .await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());
    let second = gateway.spawn_peer("e2e_p4_async_jobs_second", |_| {});
    second.wait_ready(STARTUP).await.unwrap();
    gateway.wait_for_group(&second).await;
    let instances = [&gateway.server, &second];

    let file = upload(
        port,
        &key,
        "batch",
        ("input.jsonl", "application/jsonl", &batch_lines(2)),
    )
    .await;
    assert_eq!(file.status, 200, "{}", file.body);
    let file_id = file.json()["id"].as_str().unwrap().to_owned();
    let created = send(
        port,
        &post_request(
            "/v1/batches",
            Some(&key),
            &[],
            &json!({"input_file_id": file_id, "endpoint": "/v1/chat/completions",
                    "completion_window": "24h"})
            .to_string(),
        ),
    )
    .await;
    assert_eq!(
        created.status,
        200,
        "{}\n{}",
        created.body,
        gateway.server.output_text()
    );
    let batch_id = created.json()["id"].as_str().unwrap().to_owned();
    assert_eq!(OpenAiPeer::count(&peer.state.submitted), 1);
    let accepted = job_snapshot(&gateway).await;
    assert_eq!(
        (accepted.state.as_str(), accepted.operation.as_str()),
        ("running", "async_pending"),
        "{accepted:?}"
    );
    assert_eq!(
        accepted.job_writer, accepted.operation_writer,
        "the job and the async_pending operation are written by one transaction"
    );
    assert!(holds(&job_reservations(&gateway).await));

    peer.state.stall_next_poll.store(true, Ordering::SeqCst);
    make_job_due(&gateway).await;
    let deadline = Instant::now() + Duration::from_secs(20);
    while OpenAiPeer::count(&peer.state.stalled) == 0 {
        assert!(Instant::now() < deadline, "no instance polled the job");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let stalled = job_snapshot(&gateway).await.generation;
    // The stalled instance is inside its pass and claims nothing until its poll returns, so the
    // job made due again is claimed by the other instance under the next generation.
    make_job_due(&gateway).await;
    job_snapshot_until(
        &gateway,
        "the other instance polls",
        Duration::from_secs(20),
        |job| job.generation > stalled && job.provider_status.as_deref() == Some("in_progress"),
    )
    .await;
    wait_logged(&instances, "job_poll_superseded", STALLED_POLL * 3).await;
    assert_eq!(
        job_snapshot(&gateway).await.provider_status.as_deref(),
        Some("in_progress"),
        "the stale poller's late answer was not written"
    );

    let cancel = send(
        port,
        &post_request(
            &format!("/v1/batches/{batch_id}/cancel"),
            Some(&key),
            &[],
            "",
        ),
    )
    .await;
    assert_eq!(cancel.status, 200, "{}", cancel.body);
    let cancelling = job_snapshot_until(
        &gateway,
        "the cancel reaches the provider",
        Duration::from_secs(20),
        |job| job.state == "cancelling",
    )
    .await;
    assert_eq!(OpenAiPeer::count(&peer.state.cancels), 1);
    assert_eq!(
        cancelling.operation, "async_pending",
        "a cancel settles nothing"
    );
    assert!(
        holds(&job_reservations(&gateway).await),
        "a cancel does not release the reservation"
    );

    sqlx::query!(
        "UPDATE async_jobs SET deadline_at = now() - interval '1 second',
                next_poll_at = now() - interval '1 second', poll_lease_until = NULL"
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    job_snapshot_until(
        &gateway,
        "the deadline passes",
        Duration::from_secs(20),
        |job| job.state == "timed_out" && job.operation == "uncertain",
    )
    .await;
    wait_logged(&instances, "async_job_suspended", Duration::from_secs(10)).await;
    assert!(
        holds(&job_reservations(&gateway).await),
        "an uncertain operation keeps its reservation"
    );

    peer.report("cancelled", Some(PEER_OUTPUT_FILE));
    make_job_due(&gateway).await;
    let finished = job_snapshot_until(
        &gateway,
        "the late usage settles",
        Duration::from_secs(30),
        |job| job.state == "finished" && job.operation == "settled",
    )
    .await;
    assert_eq!(finished.basis.as_deref(), Some("authoritative"));
    wait_logged(&instances, "late_usage_settled", Duration::from_secs(10)).await;
    let reservations = job_reservations(&gateway).await;
    assert!(!reservations.is_empty());
    for (state, amount, settled) in &reservations {
        assert_eq!(state, "settled", "{reservations:?}");
        assert!(
            settled.is_some_and(|settled| settled < *amount),
            "the reservation settles at the usage and the difference is released: {reservations:?}"
        );
    }
}

/// The managed resources of the database, oldest first: id and state.
async fn managed_resources(gateway: &Gateway) -> Vec<(String, String)> {
    sqlx::query!("SELECT id, state FROM managed_resources ORDER BY created_at")
        .fetch_all(gateway.pool())
        .await
        .unwrap()
        .into_iter()
        .map(|row| (row.id, row.state))
        .collect()
}

/// The binding states of a resource, sorted.
async fn binding_states(gateway: &Gateway, resource: &str) -> Vec<String> {
    sqlx::query_scalar!(
        "SELECT state FROM managed_resource_bindings WHERE resource_id = $1 ORDER BY state",
        resource
    )
    .fetch_all(gateway.pool())
    .await
    .unwrap()
}

/// Design §11 (a managed file placed on three deployments, one upload failing; a delete one
/// provider answers with a 5xx) and §8.18.7:
///
/// - with one of the three uploads refused, `min_bindings` is not met: the resource goes to
///   deletion, the two copies made are deleted at once and the refused binding, which holds no
///   provider copy, is closed `deleted` with no delete call (§8.18.7: the resource is `deleted`
///   once every binding is);
/// - a delete is answered at once and the file is 404 from then on, while the copy whose provider
///   answered 500 stays `deleting`;
/// - the compensation pass retries it, and once its retry budget is spent the resource is
///   `orphaned` with the `managed_resource_orphaned` alert, still 404 to the client.
///
/// That inference is routed only to deployments with an active binding is
/// `app::resources::router_filter::router_only_selects_deployments_with_active_binding`.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn managed_files_three_deployments_partial_failure_and_delete() {
    let peers = [
        OpenAiPeer::start().await,
        OpenAiPeer::start().await,
        OpenAiPeer::start().await,
    ];
    let bases: Vec<String> = peers.iter().map(|peer| peer.base.clone()).collect();
    let gateway = Gateway::open_seeded_configured(
        "e2e_p4_managed_files",
        &openai_seed(&bases, OPENAI_MODEL),
        None,
        |_, config| {
            set(
                config,
                "resources.reconcile_interval_minutes",
                toml::Value::Integer(1),
            );
        },
    )
    .await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());
    let file = ("notes.txt", "text/plain", "kept on three deployments");
    let deletes = || {
        peers
            .iter()
            .map(|peer| OpenAiPeer::count(&peer.state.deletes))
            .collect::<Vec<_>>()
    };

    peers[2].state.refuse_uploads.store(true, Ordering::SeqCst);
    let refused = upload(port, &key, "assistants", file).await;
    assert!(
        (500..600).contains(&refused.status),
        "one refused copy fails the upload: {} {}",
        refused.status,
        refused.body
    );
    let first = managed_resources(&gateway).await;
    assert_eq!(first.len(), 1, "{first:?}");
    assert_eq!(first[0].1, "deleted", "{first:?}");
    assert_eq!(
        binding_states(&gateway, &first[0].0).await,
        vec!["deleted", "deleted", "deleted"],
        "the copies made are deleted and the refused one is closed"
    );
    assert_eq!(deletes(), vec![1, 1, 0]);

    peers[2].state.refuse_uploads.store(false, Ordering::SeqCst);
    let stored = upload(port, &key, "assistants", file).await;
    assert_eq!(stored.status, 200, "{}", stored.body);
    let id = stored.json()["id"].as_str().unwrap().to_owned();
    assert_eq!(
        binding_states(&gateway, &id).await,
        vec!["active", "active", "active"]
    );
    let path = format!("/v1/files/{id}");
    assert_eq!(send(port, &authed("GET", &path, &key)).await.status, 200);

    peers[1].state.refuse_deletes.store(true, Ordering::SeqCst);
    let removed = send(port, &authed("DELETE", &path, &key)).await;
    assert_eq!(removed.status, 200, "{}", removed.body);
    assert_eq!(removed.json()["deleted"], true, "{}", removed.body);
    for target in [path.clone(), format!("{path}/content")] {
        let gone = send(port, &authed("GET", &target, &key)).await;
        assert_eq!(
            gone.status, 404,
            "GET {target} after the delete: {}",
            gone.body
        );
    }
    assert_eq!(
        binding_states(&gateway, &id).await,
        vec!["deleted", "deleted", "deleting"],
        "the copy whose provider answered 500 waits for the compensation"
    );
    assert_eq!(deletes(), vec![2, 2, 1]);

    sqlx::query!(
        "UPDATE managed_resource_bindings SET updated_at = now() - interval '12 hours', attempts = 23
          WHERE resource_id = $1 AND state = 'deleting'",
        id
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    let deadline = Instant::now() + RECOVERY_WAIT;
    loop {
        let state = managed_resources(&gateway)
            .await
            .into_iter()
            .find(|(resource, _)| *resource == id)
            .map(|(_, state)| state);
        if state.as_deref() == Some("orphaned") {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the resource is {state:?}:\n{}",
            gateway.server.output_text()
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    assert!(
        OpenAiPeer::count(&peers[1].state.deletes) >= 2,
        "the compensation retried the failed copy"
    );
    wait_logged(
        &[&gateway.server],
        "managed_resource_orphaned",
        Duration::from_secs(10),
    )
    .await;
    assert_eq!(
        send(port, &authed("GET", &path, &key)).await.status,
        404,
        "an orphaned file stays gone for the client"
    );
}
const LENGTH_CUT_COMPLETION: &str = r#"{"id":"chatcmpl-cut","object":"chat.completion","created":1,"model":"mistral-small-latest","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}"#;

fn text(value: &str) -> toml::Value {
    toml::Value::String(value.to_owned())
}

fn authed(method: &str, path: &str, key: &str) -> String {
    format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAuthorization: Bearer {key}\r\n\r\n"
    )
}

async fn create(port: u16, key: &str, body: &Value) -> Reply {
    send(
        port,
        &post_request("/v1/responses", Some(key), &[], &body.to_string()),
    )
    .await
}

async fn read(port: u16, key: &str, id: &str) -> Reply {
    send(port, &authed("GET", &format!("/v1/responses/{id}"), key)).await
}

fn id_of(reply: &Reply) -> String {
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()["id"]
        .as_str()
        .unwrap_or_else(|| panic!("no id: {}", reply.body))
        .to_owned()
}

/// The answer to an unknown or foreign id with the id itself taken out, so two of them compare.
fn without_id(reply: &Reply, id: &str) -> String {
    reply.body.replace(id, "<id>")
}

fn unknown_response_id() -> String {
    litellm_domain::ids::ResponseId::from_ulid(Ulid::new()).to_string()
}

async fn wait_for_status(port: u16, key: &str, id: &str, want: &str, within: Duration) -> Value {
    let deadline = Instant::now() + within;
    loop {
        let reply = read(port, key, id).await;
        assert_eq!(reply.status, 200, "{}", reply.body);
        let body = reply.json();
        if body["status"] == want {
            return body;
        }
        assert!(
            Instant::now() < deadline,
            "{id} is {} and not {want}: {body}",
            body["status"]
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

async fn deleted(gateway: &Gateway, id: &str) -> bool {
    sqlx::query_scalar!(
        r#"SELECT deleted_at IS NOT NULL AS "deleted!" FROM responses WHERE id = $1"#,
        id
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap()
}

struct NewKey<'a> {
    secret: &'a str,
    owner_user: Option<Ulid>,
    service_account: Option<Ulid>,
    predecessor: Option<Ulid>,
}

/// Inserts an active, issued key of the fixture's team and returns its id. A key of a service
/// account carries the account's role as its bound role (a DDL check); a successor takes its
/// predecessor's lineage.
async fn insert_key(gateway: &Gateway, key: NewKey<'_>) -> Ulid {
    let id = Ulid::new();
    let parsed = parse_key(key.secret).unwrap();
    let ids = gateway.ids();
    sqlx::query!(
        "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id, \
                               owner_service_account_id, bound_role, predecessor_key_id, \
                               key_hash, key_prefix, issued_at) \
         VALUES ($1::uuid, COALESCE($2::uuid, $1::uuid), $3, $4, 'active', $5, $6, \
                 CASE WHEN $6::uuid IS NULL THEN NULL ELSE 'member' END, $2, $7, $8, now())",
        to_uuid(id),
        key.predecessor.map(to_uuid),
        to_uuid(ids.org),
        to_uuid(ids.team),
        key.owner_user.map(to_uuid),
        key.service_account.map(to_uuid),
        parsed.hash.0.as_slice(),
        parsed.prefix.to_string()
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    id
}

/// A new user of the fixture's team holding `role` ("member" or "team_admin"), with a key of
/// their own; returns the key string. The change is published and awaited.
async fn team_user_key(gateway: &Gateway, role: &str) -> String {
    let user = Ulid::new();
    let ids = gateway.ids();
    sqlx::query!(
        "INSERT INTO users (id, email, home_org_id) VALUES ($1, $2, $3)",
        to_uuid(user),
        format!("{role}-{user}@example.test"),
        to_uuid(ids.org)
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO memberships (id, user_id, org_id, team_id, role, project_id) \
         VALUES ($1, $2, $3, $4, $5, $6)",
        to_uuid(Ulid::new()),
        to_uuid(user),
        to_uuid(ids.org),
        Some(to_uuid(ids.team)),
        role,
        None::<uuid::Uuid>
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    let secret = test_key();
    insert_key(
        gateway,
        NewKey {
            secret: &secret,
            owner_user: Some(user),
            service_account: None,
            predecessor: None,
        },
    )
    .await;
    gateway.publish_org_config(GROUP).await;
    secret
}

/// Turns the response cache of the gateway-wide group on and waits until a repeated chat call is
/// answered from it (design §8.5: caching is off unless the group enables it).
async fn enable_group_cache(live: &Live) {
    sqlx::query!(
        "UPDATE model_groups SET cache_policy = $2 WHERE name = $1 AND owner_org IS NULL",
        GROUP,
        json!({"enabled": true, "ttl_s": 600})
    )
    .execute(live.pool())
    .await
    .unwrap();
    live.publish_global_config().await;
    let probe = r#"{"model":"chat-main","messages":[{"role":"user","content":"cache-probe"}],"max_tokens":16}"#;
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let before = live.upstream.calls();
        for _ in 0..2 {
            let reply = send(
                live.port(),
                &post_request("/v1/chat/completions", Some(live.key()), &[], probe),
            )
            .await;
            assert_eq!(reply.status, 200, "{}", reply.body);
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        if live.upstream.calls() - before <= 1 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "the group cache is not in effect"
        );
    }
}

/// Design §11 (two identical Responses requests hit the cache), §8.5, §8.15: a hit is a new
/// resource with its own id and metadata, deleting one leaves the other, a `store = false`
/// call leaves nothing to read, and a deleted parent cannot be continued through the cache.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn responses_cache_returns_distinct_ids() {
    let live = Live::open("e2e_p4_responses_cache", Setup::default()).await;
    let (port, key) = (live.port(), live.key().to_owned());
    enable_group_cache(&live).await;

    let ask =
        |tag: &str| json!({"model": GROUP, "input": "hi", "store": true, "metadata": {"n": tag}});
    let calls = live.upstream.calls();
    let first = create(port, &key, &ask("a")).await;
    let first_id = id_of(&first);
    tokio::time::sleep(Duration::from_millis(500)).await;
    let second = create(port, &key, &ask("b")).await;
    let second_id = id_of(&second);
    assert_eq!(
        live.upstream.calls(),
        calls + 1,
        "the second call was answered from the cache: {}",
        second.body
    );
    assert_ne!(first_id, second_id, "a hit is a new resource");
    assert_eq!(first.json()["metadata"], json!({"n": "a"}));
    assert_eq!(
        second.json()["metadata"],
        json!({"n": "b"}),
        "a hit carries the metadata of its own request"
    );
    for (id, tag) in [(&first_id, "a"), (&second_id, "b")] {
        let got = read(port, &key, id).await;
        assert_eq!(got.status, 200, "{}", got.body);
        assert_eq!(got.json()["id"], id.as_str());
        assert_eq!(got.json()["metadata"], json!({"n": tag}));
    }

    let unstored = create(
        port,
        &key,
        &json!({"model": GROUP, "input": "hi", "store": false}),
    )
    .await;
    let unstored_id = id_of(&unstored);
    assert_eq!(
        read(port, &key, &unstored_id).await.status,
        404,
        "a store=false call leaves no resource to read"
    );

    let removed = send(
        port,
        &authed("DELETE", &format!("/v1/responses/{first_id}"), &key),
    )
    .await;
    assert_eq!(removed.status, 200, "{}", removed.body);
    assert_eq!(read(port, &key, &first_id).await.status, 404);
    assert_eq!(
        read(port, &key, &second_id).await.status,
        200,
        "deleting one does not touch the other"
    );
    let through_cache = create(
        port,
        &key,
        &json!({"model": GROUP, "input": "hi", "previous_response_id": first_id}),
    )
    .await;
    assert_eq!(
        through_cache.status, 404,
        "a deleted parent cannot be continued, cache or not: {}",
        through_cache.body
    );
}

/// Design §8.15: an incomplete terminal (here the upstream cut the answer at its output limit,
/// which the chat bridge reports as `incomplete_details.reason = max_output_tokens`) is stored and
/// readable with its reason and partial output, only a completed response can be continued, and
/// DELETE ends all reading. No chat upstream answers `failed`; that terminal is
/// `responses_failed_is_stored_readable_and_not_continuable`.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn responses_incomplete_is_stored_readable_and_not_continuable() {
    let upstream = Upstream::start_answering(Duration::ZERO, LENGTH_CUT_COMPLETION).await;
    let gateway = Gateway::open("e2e_p4_responses_incomplete", &upstream.base, None, |_| {}).await;
    let live = Live { gateway, upstream };
    let (port, key) = (live.port(), live.key().to_owned());

    let made = create(
        port,
        &key,
        &json!({"model": GROUP, "input": "hi", "store": true, "max_output_tokens": 16}),
    )
    .await;
    let id = id_of(&made);
    assert_eq!(made.json()["status"], "incomplete", "{}", made.body);
    assert_eq!(
        made.json()["incomplete_details"]["reason"],
        "max_output_tokens"
    );

    let got = read(port, &key, &id).await;
    assert_eq!(got.status, 200, "{}", got.body);
    let body = got.json();
    assert_eq!(body["status"], "incomplete");
    assert_eq!(body["incomplete_details"]["reason"], "max_output_tokens");
    assert!(
        body["output"].to_string().contains("\"ok\""),
        "the partial output is kept: {body}"
    );

    let calls = live.upstream.calls();
    let follow_up = create(
        port,
        &key,
        &json!({"model": GROUP, "input": "more", "previous_response_id": id}),
    )
    .await;
    assert_eq!(follow_up.status, 400, "{}", follow_up.body);
    assert_eq!(
        follow_up.json()["error"]["code"],
        "previous_response_not_completed"
    );
    assert_eq!(
        live.upstream.calls(),
        calls,
        "a refused continuation never reaches the upstream"
    );

    let removed = send(
        port,
        &authed("DELETE", &format!("/v1/responses/{id}"), &key),
    )
    .await;
    assert_eq!(removed.status, 200, "{}", removed.body);
    assert_eq!(read(port, &key, &id).await.status, 404);
}

/// Design §8.15: a Responses answer that ended `failed` (an OpenAI deployment, whose Responses
/// call is native) is stored and readable with its error, it cannot be continued and the refused
/// continuation never reaches the upstream, and DELETE ends all reading.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn responses_failed_is_stored_readable_and_not_continuable() {
    let peer = OpenAiPeer::start().await;
    let gateway = Gateway::open_seeded(
        "e2e_p4_responses_failed",
        &openai_seed(std::slice::from_ref(&peer.base), OPENAI_MODEL),
        None,
        |_| {},
    )
    .await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());

    let made = create(
        port,
        &key,
        &json!({"model": GROUP, "input": "hi", "store": true}),
    )
    .await;
    let id = id_of(&made);
    assert_eq!(made.json()["status"], "failed", "{}", made.body);
    assert_eq!(
        made.json()["error"]["code"],
        "server_error",
        "{}",
        made.body
    );
    assert_eq!(OpenAiPeer::count(&peer.state.responses), 1);

    let got = read(port, &key, &id).await;
    assert_eq!(got.status, 200, "{}", got.body);
    let body = got.json();
    assert_eq!(body["id"], id.as_str());
    assert_eq!(body["status"], "failed");
    assert_eq!(body["error"]["code"], "server_error", "{body}");

    let follow_up = create(
        port,
        &key,
        &json!({"model": GROUP, "input": "more", "previous_response_id": id}),
    )
    .await;
    assert_eq!(follow_up.status, 400, "{}", follow_up.body);
    assert_eq!(
        follow_up.json()["error"]["code"],
        "previous_response_not_completed"
    );
    assert_eq!(
        OpenAiPeer::count(&peer.state.responses),
        1,
        "a refused continuation never reaches the upstream"
    );

    let removed = send(
        port,
        &authed("DELETE", &format!("/v1/responses/{id}"), &key),
    )
    .await;
    assert_eq!(removed.status, 200, "{}", removed.body);
    assert_eq!(read(port, &key, &id).await.status, 404);
}

/// Design §8.15: a ServiceAccount's resource is read and continued by any key of the same
/// account, so a rotation (a successor key, the predecessor revoked) keeps access; a user of the
/// same team is told 404.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn service_account_continues_after_rotation() {
    let live = Live::open("e2e_p4_service_account", Setup::default()).await;
    let (port, ids) = (live.port(), *live.ids());
    let account = Ulid::new();
    sqlx::query!(
        "INSERT INTO service_accounts (id, org_id, team_id, name, role, created_by_user_id) \
         VALUES ($1, $2, $3, 'bot', 'member', $4)",
        to_uuid(account),
        to_uuid(ids.org),
        to_uuid(ids.team),
        to_uuid(ids.user)
    )
    .execute(live.pool())
    .await
    .unwrap();
    let first_key = test_key();
    let first_id = insert_key(
        &live,
        NewKey {
            secret: &first_key,
            owner_user: None,
            service_account: Some(account),
            predecessor: None,
        },
    )
    .await;
    let colleague = team_user_key(&live, "member").await;

    let made = create(
        port,
        &first_key,
        &json!({"model": GROUP, "input": "hi", "store": true}),
    )
    .await;
    let id = id_of(&made);
    let owners = sqlx::query!(
        "SELECT owner_user_id, owner_service_account_id FROM responses WHERE id = $1",
        id
    )
    .fetch_one(live.pool())
    .await
    .unwrap();
    assert_eq!(owners.owner_service_account_id, Some(to_uuid(account)));
    assert_eq!(owners.owner_user_id, None);

    let second_key = test_key();
    insert_key(
        &live,
        NewKey {
            secret: &second_key,
            owner_user: None,
            service_account: Some(account),
            predecessor: Some(first_id),
        },
    )
    .await;
    sqlx::query!(
        "UPDATE api_keys SET state = 'revoked' WHERE id = $1",
        to_uuid(first_id)
    )
    .execute(live.pool())
    .await
    .unwrap();
    live.publish_org_config(GROUP).await;

    let got = read(port, &second_key, &id).await;
    assert_eq!(got.status, 200, "{}", got.body);
    let child = create(
        port,
        &second_key,
        &json!({"model": GROUP, "input": "more", "store": true, "previous_response_id": id}),
    )
    .await;
    let child_id = id_of(&child);
    let parent = sqlx::query_scalar!(
        "SELECT previous_response_id FROM responses WHERE id = $1",
        child_id
    )
    .fetch_one(live.pool())
    .await
    .unwrap();
    assert_eq!(parent.as_deref(), Some(id.as_str()));

    let foreign = read(port, &colleague, &id).await;
    assert_eq!(foreign.status, 404, "{}", foreign.body);
}

/// Design §8.15 and §11 (a non-creator reads a same-team Response): 404 for the same-team
/// member on GET, input items and DELETE with the answer an unknown id gets, 200 for the team
/// admin, who can also continue and delete it.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn non_creator_reads_same_team_response_404_team_admin_200() {
    let live = Live::open("e2e_p4_team_visibility", Setup::default()).await;
    let (port, creator) = (live.port(), live.key().to_owned());
    let colleague = team_user_key(&live, "member").await;
    let admin = team_user_key(&live, "team_admin").await;

    let id = id_of(
        &create(
            port,
            &creator,
            &json!({"model": GROUP, "input": "hi", "store": true}),
        )
        .await,
    );
    let items = format!("/v1/responses/{id}/input_items");
    assert_eq!(read(port, &creator, &id).await.status, 200);

    let unknown = unknown_response_id();
    let unknown_answer = read(port, &colleague, &unknown).await;
    assert_eq!(unknown_answer.status, 404, "{}", unknown_answer.body);
    for (what, raw) in [
        (
            "get",
            authed("GET", &format!("/v1/responses/{id}"), &colleague),
        ),
        ("input_items", authed("GET", &items, &colleague)),
        (
            "delete",
            authed("DELETE", &format!("/v1/responses/{id}"), &colleague),
        ),
    ] {
        let reply = send(port, &raw).await;
        assert_eq!(reply.status, 404, "{what}: {}", reply.body);
        assert_eq!(
            without_id(&reply, &id),
            without_id(&unknown_answer, &unknown),
            "{what}: a foreign id is told apart from an unknown one"
        );
    }
    assert!(!deleted(&live, &id).await, "a refused delete left a mark");

    let got = read(port, &admin, &id).await;
    assert_eq!(got.status, 200, "{}", got.body);
    assert_eq!(got.json()["id"], id.as_str());
    assert_eq!(send(port, &authed("GET", &items, &admin)).await.status, 200);
    let continued = create(
        port,
        &admin,
        &json!({"model": GROUP, "input": "more", "store": true, "previous_response_id": id}),
    )
    .await;
    assert_eq!(continued.status, 200, "{}", continued.body);
    let removed = send(
        port,
        &authed("DELETE", &format!("/v1/responses/{id}"), &admin),
    )
    .await;
    assert_eq!(removed.status, 200, "{}", removed.body);
    assert!(deleted(&live, &id).await);
}

/// The `data:` events a followed stream delivers within `window`; a following stream does not
/// end while the run does not.
async fn follow(port: u16, key: &str, id: &str, query: &str, window: Duration) -> Vec<Value> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    let path = format!("/v1/responses/{id}?stream=true{query}");
    stream
        .write_all(authed("GET", &path, key).as_bytes())
        .await
        .unwrap();
    let mut raw = Vec::new();
    drop(tokio::time::timeout(window, stream.read_to_end(&mut raw)).await);
    let text = String::from_utf8_lossy(&raw).into_owned();
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str(data).ok())
        .collect()
}

fn sequence_numbers(events: &[Value]) -> Vec<u64> {
    events
        .iter()
        .map(|event| {
            event["sequence_number"]
                .as_u64()
                .unwrap_or_else(|| panic!("an event without a sequence number: {event}"))
        })
        .collect()
}

fn recovering(config: &mut toml::Table) {
    set(config, "billing.lease_ttl", text("42s"));
    set(config, "billing.pg_failover_rto", text("1s"));
    set(config, "cache.lookup_timeout", text("200ms"));
    set(config, "postgres.admission_statement_timeout", text("2s"));
    set(config, "billing.recovery_interval", text("1s"));
}

async fn background(port: u16, key: &str) -> String {
    let created = create(
        port,
        key,
        &json!({"model": GROUP, "input": "hi", "background": true, "store": true}),
    )
    .await;
    assert_eq!(created.json()["status"], "queued", "{}", created.body);
    id_of(&created)
}

/// Design §8.18.4.1: a background response is returned queued, polled to in_progress with its
/// partial output, followed and resumed by `starting_after` (only events after it), cancelled
/// (the run stops and settles on the partial evidence); a run whose gateway is killed with
/// SIGKILL is taken over after its lease expires: the resource ends `failed` with
/// `gateway_execution_lost`, its persisted partial output stays readable and its operation is
/// uncertain.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn background_responses_poll_resume_cancel_and_kill_9() {
    let upstream = StallingUpstream::start().await;
    let mut gateway = Gateway::open("e2e_p4_background", &upstream.base, None, recovering).await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());

    let cancelled = background(port, &key).await;
    upstream
        .wait_for_calls(1, || gateway.server.output_text())
        .await;
    let polled = wait_for_status(
        port,
        &key,
        &cancelled,
        "in_progress",
        Duration::from_secs(15),
    )
    .await;
    assert!(
        polled["output"].to_string().contains("kept"),
        "the persisted partial output is folded into the poll: {polled}"
    );

    tokio::time::sleep(Duration::from_secs(1)).await;
    let all = sequence_numbers(&follow(port, &key, &cancelled, "", Duration::from_secs(2)).await);
    assert!(all.len() >= 3, "{all:?}");
    assert!(all.windows(2).all(|pair| pair[0] < pair[1]), "{all:?}");
    let cut = all[0];
    let resumed = sequence_numbers(
        &follow(
            port,
            &key,
            &cancelled,
            &format!("&starting_after={cut}"),
            Duration::from_secs(2),
        )
        .await,
    );
    assert_eq!(
        resumed,
        all.iter()
            .copied()
            .filter(|seq| *seq > cut)
            .collect::<Vec<_>>(),
        "a resumed stream carries the events after `starting_after` and no other"
    );

    let cancel =
        |id: &str| post_request(&format!("/v1/responses/{id}/cancel"), Some(&key), &[], "{}");
    let asked = send(port, &cancel(&cancelled)).await;
    assert_eq!(asked.status, 200, "{}", asked.body);
    wait_for_status(port, &key, &cancelled, "cancelled", Duration::from_secs(30)).await;
    let again = send(port, &cancel(&cancelled)).await;
    assert_eq!(again.status, 200, "{}", again.body);
    assert_eq!(
        again.json()["status"],
        "cancelled",
        "a repeated cancel is idempotent"
    );
    let bases = sqlx::query_scalar!(
        r#"SELECT settlement_basis AS "basis!" FROM billing_operations
            WHERE response_id = $1 AND settlement_basis IS NOT NULL ORDER BY created_at"#,
        cancelled
    )
    .fetch_all(gateway.pool())
    .await
    .unwrap();
    assert_eq!(
        bases,
        vec!["partial_evidence".to_owned()],
        "a cancelled run settles on the partial evidence of what streamed"
    );

    let lost = background(port, &key).await;
    upstream
        .wait_for_calls(2, || gateway.server.output_text())
        .await;
    wait_for_status(port, &key, &lost, "in_progress", Duration::from_secs(15)).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    gateway.server.sigkill().unwrap();
    let peer = gateway.spawn_peer("e2e_p4_background_peer", recovering);
    peer.wait_ready(STARTUP).await.unwrap();

    let failed =
        wait_for_status(peer.port(), &key, &lost, "failed", Duration::from_secs(150)).await;
    assert_eq!(
        failed["error"]["code"], "gateway_execution_lost",
        "{failed}"
    );
    assert!(
        failed["output"].to_string().contains("kept"),
        "the persisted partial output stays readable: {failed}"
    );
    let states = sqlx::query_scalar!(
        "SELECT state FROM billing_operations WHERE response_id = $1",
        lost
    )
    .fetch_all(gateway.pool())
    .await
    .unwrap();
    assert_eq!(
        states,
        vec!["uncertain".to_owned()],
        "the lost run cannot be proven stopped, so its reservation stays"
    );
    let still = read(peer.port(), &key, &cancelled).await;
    assert_eq!(
        still.json()["status"],
        "cancelled",
        "{}",
        peer.output_text()
    );
}

async fn embed(port: u16, key: &str, inputs: usize) -> Reply {
    let texts: Vec<String> = (0..inputs).map(|n| format!("t{n}")).collect();
    send(
        port,
        &post_request(
            "/v1/embeddings",
            Some(key),
            &[],
            &json!({"model": GROUP, "input": texts}).to_string(),
        ),
    )
    .await
}

/// The sequence that counts the transactions [`track_ledger_writers`] noted.
const LEDGER_WRITER_COUNT: &str = "test_ledger_writer_count";

/// Notes, in the gateway's own database, every transaction that writes `billing_operations`: a
/// statement trigger records each writing transaction id once and advances a counting sequence
/// the first time it sees one. The transaction id counter is shared by every database of the
/// cluster, so it would also count the transactions of tests running beside this one. One `DO`
/// statement, so the setup is a single compile-time checked query.
async fn track_ledger_writers(gateway: &Gateway) {
    sqlx::query!(
        r#"DO $setup$
           BEGIN
               CREATE TABLE test_ledger_writers (xid text PRIMARY KEY);
               CREATE SEQUENCE test_ledger_writer_count;
               CREATE FUNCTION test_note_ledger_writer() RETURNS trigger LANGUAGE plpgsql AS $fn$
               BEGIN
                   INSERT INTO test_ledger_writers VALUES (pg_current_xact_id()::text)
                       ON CONFLICT DO NOTHING;
                   IF FOUND THEN
                       PERFORM nextval('test_ledger_writer_count');
                   END IF;
                   RETURN NULL;
               END $fn$;
               CREATE TRIGGER test_ledger_writer
                   AFTER INSERT OR UPDATE OR DELETE ON billing_operations
                   FOR EACH STATEMENT EXECUTE FUNCTION test_note_ledger_writer();
           END $setup$"#
    )
    .execute(gateway.pool())
    .await
    .unwrap();
}

/// The transactions that have written `billing_operations` since [`track_ledger_writers`]. The
/// sequence is named by a bound value, so the query checks at compile time against a schema that
/// does not hold it; a sequence never advanced reads as zero.
async fn ledger_writers(gateway: &Gateway) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT COALESCE(pg_sequence_last_value($1::text::regclass), 0) AS "count!""#,
        LEDGER_WRITER_COUNT
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap()
}

/// Design §11 (embeddings 2048 inputs through a max_batch = 1 provider: only 2+1 PostgreSQL
/// transactions, the 2048 part operations settled at once) and §8.4: the call becomes 2048
/// upstream calls, its 2049 ledger rows (the root and one per part) are settled by one
/// transaction, and the PostgreSQL write transactions of the call do not grow with the part
/// count. The exact 2 + 1 is the span count of `app::inference::embeddings`; here the bound is
/// far below one transaction per part.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(pg_heavy)]
async fn embeddings_2048_parts_use_two_plus_one_pg_transactions() {
    const PARTS: usize = 2048;
    let upstream = Upstream::start(Duration::ZERO).await;
    let gateway = Gateway::open_with_policy(
        "e2e_p4_embeddings_parts",
        &upstream.base,
        "mistral-embed",
        None,
        |_| {},
    )
    .await;
    let (port, key) = (gateway.port(), gateway.key().to_owned());
    sqlx::query!(
        "UPDATE deployments SET params = $1 WHERE provider = 'mistral'",
        json!({"embeddings_max_batch": 1})
    )
    .execute(gateway.pool())
    .await
    .unwrap();
    gateway.publish_global_config().await;
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let before = upstream.calls();
        assert_eq!(embed(port, &key, 3).await.status, 200);
        if upstream.calls() - before == 3 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the batch limit is not in effect"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    track_ledger_writers(&gateway).await;
    let before_one = ledger_writers(&gateway).await;
    assert_eq!(embed(port, &key, 1).await.status, 200);
    let before_many = ledger_writers(&gateway).await;
    let calls = upstream.calls();
    let reply = embed(port, &key, PARTS).await;
    let after_many = ledger_writers(&gateway).await;
    assert_eq!(reply.status, 200, "{}", gateway.server.output_text());
    assert_eq!(
        upstream.calls() - calls,
        PARTS,
        "one upstream call per part"
    );
    let body = reply.json();
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), PARTS);
    assert!(
        data.iter()
            .enumerate()
            .all(|(position, item)| item["index"] == position),
        "the vectors are in input order"
    );
    assert_eq!(
        body["usage"]["prompt_tokens"], PARTS,
        "usage is the sum of the parts"
    );

    let ledger = sqlx::query!(
        r#"SELECT count(*) AS "rows!", count(*) FILTER (WHERE state = 'settled') AS "settled!",
                  count(DISTINCT xmin::text) AS "settling_txns!"
             FROM billing_operations
            WHERE request_id = (SELECT request_id FROM billing_operations
                                 WHERE part_index = 2048 LIMIT 1)"#
    )
    .fetch_one(gateway.pool())
    .await
    .unwrap();
    assert_eq!(ledger.rows, 2049, "the root and one operation per part");
    assert_eq!(ledger.settled, 2049);
    assert_eq!(
        ledger.settling_txns, 1,
        "the 2048 parts and the root are settled by one transaction"
    );
    let one_part = before_many - before_one;
    let many_parts = after_many - before_many;
    assert!(one_part > 0, "the one-part call writes the ledger");
    assert!(
        many_parts <= one_part + 128,
        "{many_parts} ledger write transactions for {PARTS} parts against {one_part} for one: \
         the ledger commits per part"
    );
}
