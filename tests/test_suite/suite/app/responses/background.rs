//! Background Responses at the application layer (plan P4 Task 9; design §8.18.4.1): the
//! executions an instance runs, the batched recording of their events, the poll and the follow of
//! a resource that is still generating, and its replay once it ended, on the real store and Redis.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream;
use litellm_app::responses::background::{
    BackgroundRegistry, Close, ReserveError, SEQ_KEY, SeqTable, Stop, close_generating,
    fold_output, generating_body, listen_for_cancels, stored_body,
};
use litellm_app::responses::{Event, ResponsesService};
use litellm_domain::ids::ResponseId;
use litellm_domain::responses::ResponseProtocol;
use litellm_domain::responses::background::Loss;
use litellm_domain::state::response::ResponseState;
use litellm_infra_postgres::pool_auth::PgCredential;
use litellm_infra_postgres::responses::PgCancelSubscription;
use litellm_infra_redis::{KeySpace, RedisClient, RedisConfig, RedisEventWake, RedisMode};
use litellm_ports::responses::{ResponseRecord, ResponseRepo};
use litellm_protocol::responses::Item;
use litellm_protocol::sse;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use litellm_app::error::AppError;
use litellm_app::inference::ResponsesEndpoint;
use litellm_ports::provider::UpstreamError;

use super::{
    World, ask, complete, create, data_of, envelope, id_of, insert_generating, items, message,
    next_frame, principal, reader, settled, stream_of, world,
};
use crate::app::inference::rig::Scripted;
use crate::support::bounded;

pub(super) fn event(seq: u64, kind: &str, extra: Value) -> Event {
    let mut data = json!({ "type": kind, "sequence_number": seq });
    if let (Some(base), Value::Object(more)) = (data.as_object_mut(), extra) {
        base.extend(more);
    }
    Event {
        seq,
        kind: kind.to_owned(),
        data,
    }
}

pub(super) fn delta(seq: u64) -> Event {
    event(seq, "response.output_text.delta", json!({ "delta": "x" }))
}

pub(super) fn item_done(seq: u64, text: &str) -> Event {
    event(
        seq,
        "response.output_item.done",
        json!({ "output_index": 0, "item": message(text) }),
    )
}

fn frame(event: &Event) -> Bytes {
    sse::encode_event(Some(&event.kind), &event.data.to_string()).unwrap()
}

type Frames = (mpsc::Sender<Bytes>, litellm_app::inference::ClientStream);

fn frames() -> Frames {
    let (tx, rx) = mpsc::channel(512);
    let stream = stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|frame| (frame, rx))
    })
    .boxed();
    (tx, stream)
}

pub(super) async fn queued(w: &World, status: &str) -> ResponseId {
    let id = ResponseId::from_ulid(Ulid::new());
    insert_generating(w, id, status, &["hi"]).await;
    let sealed = w
        .rig
        .svc
        .responses
        .store
        .seal_envelope(
            w.rig.stack.fx.team,
            &id,
            &json!({ "model": "stub", "created_at": 1, "status": "queued", "metadata": {} }),
        )
        .await
        .unwrap();
    sqlx::query!(
        "UPDATE responses SET response_envelope = $2 WHERE id = $1",
        id.to_string(),
        sealed.as_slice()
    )
    .execute(&w.rig.stack.fx.h.pool)
    .await
    .unwrap();
    id
}

pub(super) async fn append(
    w: &World,
    id: &ResponseId,
    events: &[Event],
    first_content: bool,
) -> u64 {
    w.rig
        .svc
        .responses
        .store
        .append_events(w.rig.stack.fx.team, id, events, first_content)
        .await
        .unwrap()
}

async fn row(w: &World, id: &ResponseId) -> litellm_ports::responses::ResponseRow {
    super::row(&w.rig, id).await.unwrap()
}

pub(super) async fn stored_events(w: &World, id: &ResponseId) -> Vec<Event> {
    w.rig
        .svc
        .responses
        .store
        .events_after(w.rig.stack.fx.team, id, None, 10_000)
        .await
        .unwrap()
}

pub(super) async fn until<F, Fut>(what: &str, mut ready: F)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ready().await {
        assert!(Instant::now() < deadline, "{what} did not happen in time");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn seq_of(frame: &str) -> u64 {
    data_of(frame)["sequence_number"].as_u64().unwrap()
}

#[tokio::test]
async fn registry_refuses_over_max_and_frees_the_place_on_drop() {
    let registry = BackgroundRegistry::new(2);
    let first = registry
        .reserve(ResponseId::from_ulid(Ulid::new()))
        .unwrap();
    let _second = registry
        .reserve(ResponseId::from_ulid(Ulid::new()))
        .unwrap();
    assert_eq!(
        registry
            .reserve(ResponseId::from_ulid(Ulid::new()))
            .unwrap_err(),
        ReserveError::Capacity
    );
    assert_eq!(registry.running(), 2);
    drop(first);
    assert_eq!(registry.running(), 1);
    registry
        .reserve(ResponseId::from_ulid(Ulid::new()))
        .unwrap();
}

#[tokio::test]
async fn drain_stops_the_executions_that_outlast_the_grace_and_takes_no_new_ones() {
    let registry = BackgroundRegistry::new(4);
    let slow = registry
        .reserve(ResponseId::from_ulid(Ulid::new()))
        .unwrap();
    let token = slow.execution().token();
    registry.drain(Duration::from_millis(150)).await;
    assert!(token.is_cancelled());
    assert_eq!(slow.execution().stop(), Some(Stop::Shutdown));
    assert_eq!(
        registry
            .reserve(ResponseId::from_ulid(Ulid::new()))
            .unwrap_err(),
        ReserveError::Closing
    );
}

#[tokio::test]
async fn drain_returns_at_once_when_the_executions_end_within_the_grace() {
    let registry = BackgroundRegistry::new(4);
    let quick = registry
        .reserve(ResponseId::from_ulid(Ulid::new()))
        .unwrap();
    let token = quick.execution().token();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        drop(quick);
    });
    let started = Instant::now();
    registry.drain(Duration::from_secs(30)).await;
    assert!(started.elapsed() < Duration::from_secs(10));
    assert!(
        !token.is_cancelled(),
        "an execution that ended in time is not stopped"
    );
}

#[tokio::test]
async fn cancel_stops_only_the_local_execution_of_that_response() {
    let registry = BackgroundRegistry::new(4);
    let (a, b) = (
        ResponseId::from_ulid(Ulid::new()),
        ResponseId::from_ulid(Ulid::new()),
    );
    let (ra, rb) = (registry.reserve(a).unwrap(), registry.reserve(b).unwrap());
    assert!(registry.cancel(&a));
    assert!(ra.execution().token().is_cancelled());
    assert_eq!(ra.execution().stop(), Some(Stop::Cancelled));
    assert!(!rb.execution().token().is_cancelled());
    assert!(!registry.cancel(&ResponseId::from_ulid(Ulid::new())));
}

#[tokio::test]
async fn events_are_batched_by_250ms_or_64_and_sequence_is_dense() {
    bounded(async {
        let w = world("bg_batches").await;
        let id = queued(&w, "queued").await;
        let (tx, input) = frames();
        let recorder = w.rig.svc.responses.recorder(w.rig.stack.fx.team, id);
        let task = tokio::spawn(async move { recorder.record(input).await });
        for seq in 0..130u64 {
            tx.send(frame(&delta(seq))).await.unwrap();
        }
        until("all events written", || async {
            stored_events(&w, &id).await.len() == 130
        })
        .await;
        drop(tx);
        task.await.unwrap();
        let seqs: Vec<u64> = stored_events(&w, &id).await.iter().map(|e| e.seq).collect();
        assert_eq!(seqs, (0..130).collect::<Vec<u64>>());
        let batches = w.rig.store_counts.appended.lock().unwrap().clone();
        assert_eq!(batches.iter().sum::<usize>(), 130);
        assert!(batches.iter().all(|n| *n <= 64), "{batches:?}");
        assert!(
            batches.contains(&64),
            "a full batch is written at once: {batches:?}"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn events_reach_the_store_within_the_flush_interval_and_open_the_response() {
    bounded(async {
        let w = world("bg_interval").await;
        let id = queued(&w, "queued").await;
        let (tx, input) = frames();
        let recorder = w.rig.svc.responses.recorder(w.rig.stack.fx.team, id);
        tokio::spawn(async move { recorder.record(input).await });
        tx.send(frame(&event(0, "response.created", json!({}))))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(stored_events(&w, &id).await.len(), 1);
        assert_eq!(
            row(&w, &id).await.status,
            ResponseState::Queued,
            "an opening event is not content"
        );
        tx.send(frame(&delta(1))).await.unwrap();
        until("the first content opens the response", || async {
            row(&w, &id).await.status == ResponseState::InProgress
        })
        .await;
        assert_eq!(stored_events(&w, &id).await.len(), 2);
        tx.send(Bytes::from_static(b": keepalive\n\n"))
            .await
            .unwrap();
        drop(tx);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_late_executor_writes_no_events_after_the_response_ended() {
    bounded(async {
        let w = world("bg_late_events").await;
        let id = queued(&w, "in_progress").await;
        assert_eq!(append(&w, &id, &[delta(0)], false).await, 1);
        let ended = row(&w, &id).await;
        assert!(
            close_generating(
                &*w.rig.svc.responses.store,
                &ended,
                Close::Lost(Loss::ExecutorLost),
                256,
            )
            .await
            .unwrap()
        );
        assert_eq!(append(&w, &id, &[delta(1), delta(2)], false).await, 0);
        assert_eq!(stored_events(&w, &id).await.len(), 1);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn poll_returns_partial_output_folded_from_persisted_events() {
    bounded(async {
        let w = world("bg_poll").await;
        let id = queued(&w, "in_progress").await;
        let events = [
            event(0, "response.created", json!({})),
            delta(1),
            item_done(2, "A"),
            delta(3),
            item_done(4, "B"),
            delta(5),
        ];
        append(&w, &id, &events, true).await;
        let current = row(&w, &id).await;
        let body = generating_body(&*w.rig.svc.responses.store, &current, current.status, 2)
            .await
            .unwrap();
        assert_eq!(body["output"], json!([message("A"), message("B")]));
        assert_eq!(body["status"], "in_progress");
        assert_eq!(body["id"], id.to_string());
        assert_eq!(body["object"], "response");
        w.rig.close().await;
    })
    .await;
}

/// The events of an output item at `index` that was opened and grew to `text` without being
/// finished, from `seq` on.
pub(super) fn open_message(seq: u64, index: u64, text: &[&str]) -> Vec<Event> {
    let id = format!("msg_open_{index}");
    let mut events = vec![
        event(
            seq,
            "response.output_item.added",
            json!({"output_index": index, "item": {"id": id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}}),
        ),
        event(
            seq + 1,
            "response.content_part.added",
            json!({"item_id": id, "output_index": index, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}}),
        ),
    ];
    for (offset, piece) in (seq + 2..).zip(text) {
        events.push(event(
            offset,
            "response.output_text.delta",
            json!({"item_id": id, "output_index": index, "content_index": 0, "delta": piece, "logprobs": []}),
        ));
    }
    events
}

/// The message an open item folds to, with `status`.
pub(super) fn folded_message(index: u64, text: &str, status: &str) -> Value {
    json!({
        "id": format!("msg_open_{index}"), "type": "message", "status": status, "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    })
}

/// User ruling 2026-12-04 (design §8.18.4.1): an item that is still open folds from its persisted
/// deltas with the status `in_progress`, after the finished items, which keep their shape.
#[test]
fn an_open_item_folds_from_its_deltas_as_in_progress_after_the_finished_ones() {
    let mut events = vec![event(0, "response.created", json!({})), item_done(1, "A")];
    events.extend(open_message(2, 1, &["ke", "pt"]));
    assert_eq!(
        fold_output(&events),
        vec![message("A"), folded_message(1, "kept", "in_progress")]
    );

    let mut finished = events.clone();
    finished.push(event(
        6,
        "response.output_item.done",
        json!({"output_index": 1, "item": message("kept")}),
    ));
    assert_eq!(
        fold_output(&finished),
        vec![message("A"), message("kept")],
        "the done event replaces the open item in its place"
    );
}

#[test]
fn open_reasoning_and_function_call_items_fold_their_deltas() {
    let events = [
        event(
            0,
            "response.output_item.added",
            json!({"output_index": 0, "item": {"id": "rs_0", "type": "reasoning", "status": "in_progress", "summary": []}}),
        ),
        event(
            1,
            "response.reasoning_summary_part.added",
            json!({"item_id": "rs_0", "output_index": 0, "summary_index": 0, "part": {"type": "summary_text", "text": ""}}),
        ),
        event(
            2,
            "response.reasoning_summary_text.delta",
            json!({"item_id": "rs_0", "output_index": 0, "summary_index": 0, "delta": "think"}),
        ),
        event(
            3,
            "response.output_item.added",
            json!({"output_index": 1, "item": {"id": "fc_1", "type": "function_call", "status": "in_progress", "call_id": "c1", "name": "f", "arguments": ""}}),
        ),
        event(
            4,
            "response.function_call_arguments.delta",
            json!({"item_id": "fc_1", "output_index": 1, "delta": "{\"a\":"}),
        ),
        event(
            5,
            "response.function_call_arguments.delta",
            json!({"item_id": "fc_1", "output_index": 1, "delta": "1}"}),
        ),
    ];
    assert_eq!(
        fold_output(&events),
        vec![
            json!({"id": "rs_0", "type": "reasoning", "status": "in_progress", "summary": [{"type": "summary_text", "text": "think"}]}),
            json!({"id": "fc_1", "type": "function_call", "status": "in_progress", "call_id": "c1", "name": "f", "arguments": "{\"a\":1}"}),
        ]
    );
}

#[test]
fn a_delta_for_an_item_that_was_never_opened_changes_nothing() {
    let events = [
        item_done(0, "A"),
        event(
            1,
            "response.output_text.delta",
            json!({"output_index": 0, "content_index": 0, "delta": "late"}),
        ),
        event(
            2,
            "response.output_text.delta",
            json!({"output_index": 7, "content_index": 0, "delta": "orphan"}),
        ),
    ];
    assert_eq!(fold_output(&events), vec![message("A")]);
}

#[tokio::test]
async fn poll_folds_the_open_item_of_a_generating_resource() {
    bounded(async {
        let w = world("bg_poll_open_item").await;
        let id = queued(&w, "in_progress").await;
        let mut events = vec![event(0, "response.created", json!({}))];
        events.extend(open_message(1, 0, &["kept"]));
        append(&w, &id, &events, true).await;
        let current = row(&w, &id).await;
        let body = generating_body(&*w.rig.svc.responses.store, &current, current.status, 2)
            .await
            .unwrap();
        assert_eq!(
            body["output"],
            json!([folded_message(0, "kept", "in_progress")])
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn second_instance_resumes_stream_with_starting_after_with_continuous_seq() {
    bounded(async {
        let w = world("bg_resume").await;
        let id = queued(&w, "in_progress").await;
        let team = w.rig.stack.fx.team;
        let first = [
            event(0, "response.created", json!({})),
            delta(1),
            item_done(2, "A"),
            delta(3),
            delta(4),
        ];
        append(&w, &id, &first, true).await;
        let responses = &w.rig.svc.responses;
        let mut stream = responses.follow(team, id, Some(2));
        let got = [
            seq_of(&next_frame(&mut stream).await.unwrap()),
            seq_of(&next_frame(&mut stream).await.unwrap()),
        ];
        assert_eq!(got, [3, 4]);
        append(&w, &id, &[item_done(5, "B")], false).await;
        responses.wake.publish(&id, 5).await;
        let live = next_frame(&mut stream).await.unwrap();
        assert_eq!(seq_of(&live), 5);
        let current = row(&w, &id).await;
        close_generating(
            &*responses.store,
            &current,
            Close::Lost(Loss::ExecutorLost),
            256,
        )
        .await
        .unwrap();
        let closing = next_frame(&mut stream).await.unwrap();
        let closing = data_of(&closing);
        assert_eq!(closing["type"], "response.failed");
        assert_eq!(closing["sequence_number"], 6);
        assert_eq!(
            closing["response"]["error"]["code"],
            "gateway_execution_lost"
        );
        assert!(
            next_frame(&mut stream).await.is_none(),
            "the stream ends with the resource"
        );
        w.rig.close().await;
    })
    .await;
}

fn unreachable_wake(prefix: &str) -> RedisEventWake {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut cfg = RedisConfig::new(RedisMode::Single {
        url: SecretValue::new(format!("redis://127.0.0.1:{port}")),
    });
    cfg.connect_timeout = Duration::from_millis(300);
    cfg.key_prefix = prefix.to_owned();
    RedisEventWake::new(RedisClient::connect_lazy(cfg), KeySpace::new(prefix))
}

#[tokio::test]
async fn redis_down_falls_back_to_pg_polling() {
    bounded(async {
        let w = world("bg_redis_down").await;
        let id = queued(&w, "in_progress").await;
        let team = w.rig.stack.fx.team;
        let svc = &w.rig.svc.responses;
        let down = ResponsesService {
            store: Arc::clone(&svc.store),
            cfg: svc.cfg,
            registry: Arc::clone(&svc.registry),
            wake: Arc::new(unreachable_wake(w.rig.stack.redis.prefix())),
        };
        let mut stream = down.follow(team, id, None);
        let write = async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            append(&w, &id, &[delta(0)], true).await;
        };
        let (_, frame) = tokio::join!(write, next_frame(&mut stream));
        let frame = frame.unwrap();
        assert_eq!(seq_of(&frame), 0);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn terminal_deletes_events_and_replay_from_row_keeps_original_seq() {
    bounded(async {
        let w = world("bg_replay").await;
        let id = queued(&w, "in_progress").await;
        let team = w.rig.stack.fx.team;
        append(&w, &id, &[event(0, "response.created", json!({})), delta(1)], true).await;
        let items: Vec<Item> = ["A", "B"]
            .iter()
            .map(|text| serde_json::from_value(message(text)).unwrap())
            .collect();
        let store = &w.rig.svc.responses.store;
        let output = store.put_items(team, &items).await.unwrap();
        let table = SeqTable { items: vec![3, 9], terminal: Some(12) };
        let envelope = store
            .seal_envelope(
                team,
                &id,
                &json!({ "model": "stub", "created_at": 1, "status": "completed", (SEQ_KEY): table }),
            )
            .await
            .unwrap();
        let before = row(&w, &id).await;
        let now = jiff::Timestamp::now();
        let record = ResponseRecord {
            id,
            team,
            user: Some(w.rig.stack.fx.owner),
            service_account: None,
            key: w.rig.stack.key.key,
            model_group: w.group,
            origin_deployment: None,
            previous_response: None,
            depth: 0,
            protocol: ResponseProtocol::Responses,
            background: true,
            status: ResponseState::Completed,
            input_snapshot: before.input_snapshot.clone(),
            output_items: output,
            envelope,
            usage: None,
            created_at: now,
            expires_at: now + jiff::SignedDuration::from_hours(1),
        };
        w.rig.responses_repo.persist_terminal(&record).await.unwrap();
        assert!(stored_events(&w, &id).await.is_empty(), "the settlement drops the events");

        let ended = row(&w, &id).await;
        let (body, seqs) = stored_body(&**store, &ended).await.unwrap();
        assert!(body.get(SEQ_KEY).is_none(), "the private table is not part of the resource");
        assert_eq!(seqs, table);

        let responses = &w.rig.svc.responses;
        let mut all = responses.follow(team, id, None);
        let mut seen = Vec::new();
        while let Some(frame) = next_frame(&mut all).await {
            seen.push((seq_of(&frame), data_of(&frame)["type"].as_str().unwrap().to_owned()));
        }
        assert_eq!(
            seen,
            [
                (0, "response.created".to_owned()),
                (3, "response.output_item.done".to_owned()),
                (9, "response.output_item.done".to_owned()),
                (12, "response.completed".to_owned()),
            ]
        );
        let mut resumed = responses.follow(team, id, Some(3));
        let mut after = Vec::new();
        while let Some(frame) = next_frame(&mut resumed).await {
            after.push(seq_of(&frame));
        }
        assert_eq!(after, [9, 12]);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn request_cancel_marks_the_row_and_stops_the_local_execution() {
    bounded(async {
        let w = world("bg_request_cancel").await;
        let id = queued(&w, "in_progress").await;
        let responses = &w.rig.svc.responses;
        let registration = responses.registry.reserve(id).unwrap();
        assert!(responses.request_cancel(&id).await.unwrap());
        assert_eq!(registration.execution().stop(), Some(Stop::Cancelled));
        let marked = row(&w, &id).await;
        assert!(marked.cancel_requested_at.is_some());
        assert!(
            responses.request_cancel(&id).await.unwrap(),
            "a second request is idempotent"
        );
        let missing = ResponseId::from_ulid(Ulid::new());
        assert!(!responses.request_cancel(&missing).await.unwrap());
        let ended = queued(&w, "in_progress").await;
        let current = row(&w, &ended).await;
        close_generating(
            &*responses.store,
            &current,
            Close::Lost(Loss::ExecutorLost),
            256,
        )
        .await
        .unwrap();
        assert!(
            !responses.request_cancel(&ended).await.unwrap(),
            "an ended resource has nothing to cancel"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_cancel_announced_on_pg_stops_the_execution_of_another_instance() {
    bounded(async {
        let w = world("bg_cancel_notify").await;
        let id = queued(&w, "in_progress").await;
        let registry = BackgroundRegistry::new(4);
        let registration = registry.reserve(id).unwrap();
        let url = SecretValue::new(w.rig.stack.fx.h.db.url());
        let subscription =
            PgCancelSubscription::connect(&url, &PgCredential::Url, "t9_cancel_listener")
                .await
                .unwrap();
        let shutdown = CancellationToken::new();
        let listener = {
            let registry = Arc::clone(&registry);
            let shutdown = shutdown.clone();
            tokio::spawn(async move { listen_for_cancels(subscription, &registry, shutdown).await })
        };
        assert!(w.rig.svc.responses.store.request_cancel(&id).await.unwrap());
        until("the announced cancel reached the executor", || async {
            registration.execution().stop() == Some(Stop::Cancelled)
        })
        .await;
        shutdown.cancel();
        listener.await.unwrap();
        w.rig.close().await;
    })
    .await;
}

pub(super) fn background(text: &str) -> Value {
    let mut body = ask(text);
    body["background"] = json!(true);
    body
}

pub(super) fn usage() -> litellm_domain::usage::Usage {
    litellm_domain::usage::Usage {
        input_uncached: 10,
        output_text: 20,
        ..litellm_domain::usage::Usage::default()
    }
}

pub(super) fn opening() -> Scripted {
    Scripted::Chunk(json!({
        "type": "response.created",
        "response": {"id": "resp_upstream", "object": "response", "status": "in_progress",
                     "model": "stub", "output": []},
    }))
}

pub(super) fn text_delta() -> Scripted {
    Scripted::Chunk(json!({
        "type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0,
        "content_index": 0, "delta": "partial",
    }))
}

pub(super) fn item_finished(text: &str) -> Scripted {
    Scripted::Chunk(json!({
        "type": "response.output_item.done", "output_index": 0, "item": message(text),
    }))
}

/// A run that produces one finished item and then waits on the upstream for ever.
pub(super) fn stalling() -> Vec<Scripted> {
    vec![
        opening(),
        text_delta(),
        item_finished("kept"),
        Scripted::Stall,
    ]
}

pub(super) async fn until_status(
    w: &World,
    id: &ResponseId,
    status: ResponseState,
) -> litellm_ports::responses::ResponseRow {
    for _ in 0..500 {
        let current = row(w, id).await;
        if current.status == status {
            return current;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{id} did not reach {status:?}");
}

async fn basis_of_operations(w: &World) -> Vec<String> {
    sqlx::query_scalar!(
        r#"SELECT settlement_basis AS "basis!" FROM billing_operations
            WHERE settlement_basis IS NOT NULL ORDER BY created_at"#
    )
    .fetch_all(&w.rig.stack.fx.h.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn create_returns_queued_after_admission_commit_and_no_id_on_admission_failure() {
    bounded(async {
        let w = super::world_limited("bg_create_limited", 1).await;
        w.rig.stub_responses.script(stream_of("hello", &usage()));
        let queued = complete(create(&w.rig, background("hi")).await.unwrap());
        assert_eq!(
            queued.status,
            Some(litellm_protocol::responses::Status::Queued)
        );
        assert_eq!(queued.extra["background"], json!(true));
        assert!(queued.output.is_empty());
        let id = id_of(&queued);
        assert!(row(&w, &id).await.background);
        assert_eq!(super::count_rows(&w.rig).await, 1);

        let refused = create(&w.rig, background("again")).await.unwrap_err();
        assert!(matches!(refused, AppError::Admission(_)), "{refused:?}");
        assert_eq!(
            super::count_rows(&w.rig).await,
            1,
            "a refused request leaves no row"
        );
        until_status(&w, &id, ResponseState::Completed).await;
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn background_requires_store_and_an_owner() {
    bounded(async {
        let w = world("bg_requires_store").await;
        let mut body = background("hi");
        body["store"] = json!(false);
        let refused = create(&w.rig, body).await.unwrap_err();
        assert!(
            matches!(refused, AppError::BackgroundRequiresStore),
            "{refused:?}"
        );
        assert_eq!(super::count_rows(&w.rig).await, 0);
        assert_eq!(
            w.rig.svc.responses.registry.running(),
            0,
            "the place was freed"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn client_disconnect_does_not_stop_execution() {
    bounded(async {
        let w = world("bg_disconnect").await;
        let mut script = vec![
            opening(),
            text_delta(),
            Scripted::Pause(Duration::from_millis(600)),
        ];
        script.extend(stream_of("done", &usage()).into_iter().skip(2));
        w.rig.stub_responses.script(script);
        let inbound = w.rig.inbound(background("hi"), &[]);
        let gone = inbound.cancel.clone();
        let queued = complete(
            w.rig
                .pipeline::<ResponsesEndpoint>()
                .run(inbound)
                .await
                .unwrap(),
        );
        gone.cancel();
        let id = id_of(&queued);
        let ended = until_status(&w, &id, ResponseState::Completed).await;
        assert_eq!(items(&w.rig, &ended, true).await, vec![message("done")]);
        settled(&w.rig, 1).await;
        assert_eq!(
            basis_of_operations(&w).await,
            vec!["authoritative".to_owned()]
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn completed_background_response_replays_with_the_seq_of_its_live_events() {
    bounded(async {
        let w = world("bg_seq_table").await;
        let mut script = vec![
            opening(),
            text_delta(),
            item_finished("kept"),
            Scripted::Pause(Duration::from_millis(1500)),
        ];
        script.extend(stream_of("kept", &usage()).into_iter().skip(3));
        w.rig.stub_responses.script(script);
        let queued = complete(create(&w.rig, background("hi")).await.unwrap());
        let id = id_of(&queued);
        until("the finished item is persisted", || async {
            stored_events(&w, &id)
                .await
                .iter()
                .any(|event| event.kind == "response.output_item.done")
        })
        .await;
        let live = stored_events(&w, &id).await;
        let seqs: Vec<u64> = live.iter().map(|event| event.seq).collect();
        assert_eq!(
            seqs,
            (0..live.len() as u64).collect::<Vec<_>>(),
            "dense from zero"
        );
        let finished = live
            .iter()
            .find(|event| event.kind == "response.output_item.done")
            .unwrap()
            .seq;

        let ended = until_status(&w, &id, ResponseState::Completed).await;
        assert!(
            stored_events(&w, &id).await.is_empty(),
            "the settlement drops the events"
        );
        let team = w.rig.stack.fx.team;
        let mut replay = w.rig.svc.responses.follow(team, id, None);
        let mut replayed = Vec::new();
        while let Some(frame) = next_frame(&mut replay).await {
            replayed.push((
                seq_of(&frame),
                data_of(&frame)["type"].as_str().unwrap().to_owned(),
            ));
        }
        let kinds: Vec<&str> = replayed.iter().map(|(_, kind)| kind.as_str()).collect();
        assert_eq!(
            kinds,
            [
                "response.created",
                "response.output_item.done",
                "response.completed"
            ]
        );
        assert_eq!(
            replayed[1].0, finished,
            "the item keeps the number it was streamed with"
        );
        assert!(replayed[2].0 > finished);
        assert_eq!(items(&w.rig, &ended, true).await, vec![message("kept")]);
        let body = envelope(&w.rig, &ended).await;
        assert!(body.get("output").is_none());
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn cancel_terminates_upstream_and_settles_partial() {
    bounded(async {
        let w = world("bg_cancel").await;
        w.rig.stub_responses.script(stalling());
        let queued = complete(create(&w.rig, background("hi")).await.unwrap());
        let id = id_of(&queued);
        until("the item is persisted", || async {
            !stored_events(&w, &id).await.is_empty()
        })
        .await;
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let cancelled = reader(&w.rig)
            .cancel(&owner, &id.to_string())
            .await
            .unwrap();
        assert_eq!(cancelled.body["status"], "cancelled");
        let ended = row(&w, &id).await;
        assert_eq!(ended.status, ResponseState::Cancelled);
        assert_eq!(items(&w.rig, &ended, true).await, vec![message("kept")]);
        settled(&w.rig, 1).await;
        assert_eq!(
            basis_of_operations(&w).await,
            vec!["partial_evidence".to_owned()]
        );
        assert_eq!(w.rig.svc.responses.registry.running(), 0);

        let again = reader(&w.rig)
            .cancel(&owner, &id.to_string())
            .await
            .unwrap();
        assert_eq!(
            again.body["status"], "cancelled",
            "a cancel of an ended resource is idempotent"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn cancel_is_400_on_non_background_and_foreign_viewer_is_404() {
    bounded(async {
        let mut w = world("bg_cancel_rules").await;
        let plain = complete(create(&w.rig, ask("plain")).await.unwrap());
        let plain_id = id_of(&plain).to_string();
        w.rig.stub_responses.script(stalling());
        let queued = complete(create(&w.rig, background("hi")).await.unwrap());
        let id = id_of(&queued);
        until_status(&w, &id, ResponseState::InProgress).await;
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let colleague = super::member_key(&w.rig, "colleague@example.test").await;
        let outsider = super::other_team_key(&mut w.rig, "elsewhere").await;
        let reader = reader(&w.rig);

        let terminal = reader.cancel(&owner, &plain_id).await.unwrap();
        assert_eq!(
            terminal.body["status"], "completed",
            "a terminal resource is returned as it is"
        );
        for stranger in [
            principal(&w.rig, &colleague).await,
            principal(&w.rig, &outsider).await,
        ] {
            let cancel = reader.cancel(&stranger, &id.to_string()).await;
            let poll = reader.get(&stranger, &id.to_string()).await;
            let follow = reader.follow(&stranger, &id.to_string(), None).await;
            assert!(matches!(cancel, Err(AppError::NotFound)), "{cancel:?}");
            assert!(matches!(poll, Err(AppError::NotFound)), "{poll:?}");
            assert!(
                matches!(follow, Err(AppError::NotFound)),
                "{:?}",
                follow.map(|_| ())
            );
        }
        assert_eq!(
            row(&w, &id).await.status,
            ResponseState::InProgress,
            "a stranger's cancel changed nothing"
        );
        w.rig.svc.responses.request_cancel(&id).await.unwrap();
        until_status(&w, &id, ResponseState::Cancelled).await;
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn foreground_in_flight_resource_is_identified_by_its_operation() {
    bounded(async {
        let mut w = world("bg_in_flight").await;
        w.rig
            .stub_responses
            .pause
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let pending = {
            let inbound = w.rig.inbound(ask("slow"), &[]);
            let pipeline = w.rig.pipeline::<ResponsesEndpoint>();
            tokio::spawn(async move { pipeline.run(inbound).await })
        };
        w.rig.stub_responses.entered.notified().await;
        let id = sqlx::query_scalar!(
            r#"SELECT response_id AS "id!" FROM billing_operations WHERE response_id IS NOT NULL"#
        )
        .fetch_one(&w.rig.stack.fx.h.pool)
        .await
        .unwrap();
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let outsider = super::other_team_key(&mut w.rig, "elsewhere").await;
        let reader = reader(&w.rig);
        assert!(matches!(
            reader.get(&owner, &id).await,
            Err(AppError::ResourceNotReady)
        ));
        assert!(matches!(
            reader.delete(&owner, &id).await,
            Err(AppError::ResourceNotReady)
        ));
        assert!(matches!(
            reader.cancel(&owner, &id).await,
            Err(AppError::InvalidRequest { .. })
        ));
        assert!(matches!(
            reader.get(&*principal(&w.rig, &outsider).await, &id).await,
            Err(AppError::NotFound)
        ));
        w.rig.stub_responses.release.notify_one();
        let done = pending.await.unwrap().unwrap();
        assert_eq!(id_of(&complete(done)).to_string(), id);
        assert_eq!(
            reader.get(&owner, &id).await.unwrap().body["status"],
            "completed"
        );
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_background_call_that_fails_before_its_stream_fails_the_row() {
    bounded(async {
        let w = world("bg_fails").await;
        w.rig
            .stub_responses
            .script(vec![Scripted::Fail(UpstreamError {
                class: litellm_domain::router::UpstreamErrorClass::Server,
                status: Some(500),
                provider_code: None,
                retry_after: None,
                sent: true,
            })]);
        let queued = complete(create(&w.rig, background("hi")).await.unwrap());
        let id = id_of(&queued);
        let ended = until_status(&w, &id, ResponseState::Failed).await;
        let body = envelope(&w.rig, &ended).await;
        assert!(body["error"]["code"].is_string());
        assert_eq!(w.rig.svc.responses.registry.running(), 0);
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn shutdown_grace_cancels_and_settles() {
    bounded(async {
        let w = world("bg_shutdown").await;
        w.rig.stub_responses.script(stalling());
        let queued = complete(create(&w.rig, background("hi")).await.unwrap());
        let id = id_of(&queued);
        until("the item is persisted", || async {
            !stored_events(&w, &id).await.is_empty()
        })
        .await;
        w.rig
            .svc
            .responses
            .registry
            .drain(Duration::from_millis(300))
            .await;
        let ended = until_status(&w, &id, ResponseState::Failed).await;
        let body = envelope(&w.rig, &ended).await;
        assert_eq!(body["error"]["code"], "gateway_shutdown");
        assert_eq!(items(&w.rig, &ended, true).await, vec![message("kept")]);
        settled(&w.rig, 1).await;
        assert_eq!(
            basis_of_operations(&w).await,
            vec!["partial_evidence".to_owned()]
        );
        let refused = create(&w.rig, background("late")).await.unwrap_err();
        assert!(matches!(refused, AppError::ShuttingDown), "{refused:?}");
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn over_max_background_executions_is_429_and_nothing_is_admitted() {
    bounded(async {
        let w = world("bg_capacity").await;
        let registry = &w.rig.svc.responses.registry;
        let held: Vec<_> = (0..w.rig.svc.responses.cfg.background.max_executions)
            .map(|_| {
                registry
                    .reserve(ResponseId::from_ulid(Ulid::new()))
                    .unwrap()
            })
            .collect();
        let refused = create(&w.rig, background("hi")).await.unwrap_err();
        assert!(
            matches!(refused, AppError::BackgroundCapacity),
            "{refused:?}"
        );
        assert_eq!(super::count_rows(&w.rig).await, 0);
        let operations = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM billing_operations"#)
            .fetch_one(&w.rig.stack.fx.h.pool)
            .await
            .unwrap();
        assert_eq!(operations, 0, "no operation was admitted");
        drop(held);
        w.rig.stub_responses.script(stream_of("ok", &usage()));
        complete(create(&w.rig, background("hi")).await.unwrap());
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn following_a_running_background_response_ends_with_its_closing_event() {
    bounded(async {
        let w = world("bg_follow_pipeline").await;
        let mut script = vec![
            opening(),
            text_delta(),
            Scripted::Pause(Duration::from_millis(500)),
        ];
        script.extend(stream_of("fin", &usage()).into_iter().skip(2));
        w.rig.stub_responses.script(script);
        let queued = complete(create(&w.rig, background("hi")).await.unwrap());
        let id = id_of(&queued);
        let owner = principal(&w.rig, &w.rig.stack.key.secret).await;
        let mut stream = reader(&w.rig)
            .follow(&owner, &id.to_string(), None)
            .await
            .unwrap()
            .body;
        let mut kinds = Vec::new();
        let mut last = None;
        while let Some(frame) = next_frame(&mut stream).await {
            let seq = seq_of(&frame);
            assert!(
                last.is_none_or(|before| seq > before),
                "events arrive in order"
            );
            last = Some(seq);
            kinds.push(data_of(&frame)["type"].as_str().unwrap().to_owned());
        }
        assert_eq!(kinds.first().map(String::as_str), Some("response.created"));
        assert_eq!(kinds.last().map(String::as_str), Some("response.completed"));
        w.rig.close().await;
    })
    .await;
}

const INTERNAL_DETAIL: &str = "https://internal-host:5432/secret";
const CREDENTIAL_ID: &str = "cred_01HZ0INTERNAL";

fn leaky_upstream_error() -> UpstreamError {
    UpstreamError {
        class: litellm_domain::router::UpstreamErrorClass::Server,
        status: Some(500),
        provider_code: Some(format!("{INTERNAL_DETAIL} {CREDENTIAL_ID}")),
        retry_after: None,
        sent: true,
    }
}

#[test]
fn client_message_never_carries_internal_detail() {
    for error in [
        AppError::Upstream(leaky_upstream_error()),
        AppError::Internal("db at https://internal-host:5432/secret cred_01HZ0INTERNAL"),
    ] {
        let shown = error.client_message();
        assert!(
            !shown.contains("internal-host") && !shown.contains(CREDENTIAL_ID),
            "{shown}"
        );
        assert!(!shown.is_empty());
    }
}

#[tokio::test]
async fn a_failed_background_response_stores_only_the_client_safe_message() {
    bounded(async {
        let w = world("bg_safe_message").await;
        w.rig
            .stub_responses
            .script(vec![Scripted::Fail(leaky_upstream_error())]);
        let queued = complete(create(&w.rig, background("hi")).await.unwrap());
        let id = id_of(&queued);
        let ended = until_status(&w, &id, ResponseState::Failed).await;
        let body = envelope(&w.rig, &ended).await;
        assert!(body["error"]["code"].is_string());
        let shown = body["error"]["message"].as_str().unwrap();
        assert_eq!(
            shown,
            AppError::Upstream(leaky_upstream_error()).client_message()
        );
        assert!(!body.to_string().contains("internal-host"), "{body}");
        assert!(!body.to_string().contains(CREDENTIAL_ID), "{body}");
        w.rig.close().await;
    })
    .await;
}

#[tokio::test]
async fn concurrency_permit_is_renewed_for_the_whole_execution() {
    bounded(async {
        let setup = crate::app::admission::e2e::Setup {
            team_policy: Some(crate::app::admission::e2e::policy(
                None,
                Some(crate::app::admission::e2e::rates(
                    Some(100),
                    Some(100_000),
                    Some(5),
                )),
            )),
            permit_ttl: Duration::from_secs(1),
            ..crate::app::admission::e2e::Setup::default()
        };
        let w = super::world_setup("bg_permit_renewal", setup).await;
        w.rig.stub_responses.script(stalling());
        let queued = complete(create(&w.rig, background("hi")).await.unwrap());
        let id = id_of(&queued);
        until("the item is persisted", || async {
            !stored_events(&w, &id).await.is_empty()
        })
        .await;
        let scope = w.rig.stack.team_scope();
        tokio::time::sleep(Duration::from_millis(2500)).await;
        let held = w.rig.stack.permits(&scope).await;
        assert_eq!(
            held.len(),
            1,
            "a running execution still holds its permit: {held:?}"
        );
        let now_ms = jiff::Timestamp::now().as_millisecond() as f64;
        assert!(
            held[0].1 > now_ms,
            "the permit was renewed past its ttl: {held:?}"
        );

        w.rig
            .svc
            .responses
            .registry
            .drain(Duration::from_millis(300))
            .await;
        until_status(&w, &id, ResponseState::Failed).await;
        settled(&w.rig, 1).await;
        until("the permit is given back", || async {
            w.rig.stack.permits(&scope).await.is_empty()
        })
        .await;
        w.rig.close().await;
    })
    .await;
}
