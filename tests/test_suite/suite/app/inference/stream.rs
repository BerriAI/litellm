//! Streaming through `CallPipeline` (plan Task 22; design §8.3, §8.4, ADR-018): the commit point,
//! the protocol endings after it, the settlement of a stream that ends in each way, the usage the
//! gateway asks for and strips, keepalive lines and the choice among hedged attempts.
//!
//! D2 exception (plan E-T21-1 ruling, extended to streams by the control side): the upstream of
//! the pipeline cases is the typed `ChatProvider` stub of `rig` (`StubChat`), which yields the
//! chunk sequence a test scripts. The chunks and usage are chosen by the tests and serve only to
//! check this repository's commit point, settlement arithmetic and control flow; the stub
//! imitates no provider's bytes. Real-byte stream replays are Part B (ollama live, recordings).

use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use litellm_app::error::AppError;
use litellm_app::inference::{
    CallEndpoint, ChatEndpoint, ClientStream, Committer, CompletionsEndpoint, MessagesEndpoint,
    Release, ResponseBody, inject_include_usage, post_commit_error_frames, strip_usage_chunk,
};
use litellm_app::plugins::{FailureMode, PluginBinding, PluginMode};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{
    BillingEvent, PartialEvidence, PartialReason, SafetyFactor, SettlementBasis,
};
use litellm_domain::controls::rules::GroupFlag;
use litellm_domain::ids::DeploymentId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::commit::{AttemptState, CommitBuffer, EventKind};
use litellm_domain::router::policy::{Hedge, RoutingPolicy};
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_tokenizer::{Encoding, TiktokenTokenizer};
use litellm_ports::plugin::{
    CallContextView, ChunkView, HookSet, Plugin, PluginOutcome, PluginResult,
};
use litellm_ports::provider::{Protocol, UpstreamError};
use litellm_ports::tokenizer::Tokenizer;
use litellm_protocol::{chat, completions, messages};
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};

use super::rig::{Rig, STUB, STUB_MESSAGES, Scripted, closed_base, delta, finish, usage_chunk};
use super::success::{PRICED_MODEL, expected_cost};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

pub(super) const DONE: &str = "data: [DONE]\n\n";
const KEEPALIVE: &str = ": keepalive\n\n";

pub(super) fn quick(edit: impl FnOnce(&mut RoutingPolicy)) -> GroupPolicy {
    let mut routing = RoutingPolicy::default();
    routing.retry.base_ms = 1;
    routing.retry.max_ms = 1;
    edit(&mut routing);
    GroupPolicy {
        routing,
        ..GroupPolicy::default()
    }
}

pub(super) async fn stubbed(rig: &mut Rig, name: &str) -> DeploymentId {
    stubbed_with(rig, name, quick(|_| {}), 1).await
}

async fn stubbed_with(
    rig: &mut Rig,
    name: &str,
    policy: GroupPolicy,
    count: usize,
) -> DeploymentId {
    let group = rig.group(name, ModelGroupKind::Exact, policy).await;
    let mut first = None;
    for _ in 0..count {
        let id = rig
            .deployment(group, STUB, closed_base(), PRICED_MODEL)
            .await;
        first.get_or_insert(id);
    }
    rig.publish().await;
    first.expect("at least one deployment")
}

pub(super) fn streamed(model: &str) -> Value {
    json!({ "model": model, "stream": true, "messages": [{ "role": "user", "content": "hi" }] })
}

fn text(frame: &Bytes) -> String {
    String::from_utf8_lossy(frame).into_owned()
}

pub(super) fn overloaded() -> UpstreamError {
    UpstreamError {
        class: UpstreamErrorClass::Overloaded,
        status: Some(529),
        provider_code: None,
        retry_after: None,
        sent: true,
    }
}

pub(super) async fn frame(body: &mut ClientStream) -> Option<String> {
    tokio::time::timeout(Duration::from_secs(20), body.next())
        .await
        .expect("the stream stalled")
        .map(|frame| text(&frame))
}

pub(super) async fn all_frames(mut body: ClientStream) -> Vec<String> {
    let mut frames = Vec::new();
    while let Some(next) = frame(&mut body).await {
        frames.push(next);
    }
    frames
}

pub(super) fn body_of(
    response: litellm_app::inference::CallResponse<ChatEndpoint>,
) -> ClientStream {
    match response.body {
        ResponseBody::Stream(body) => body,
        ResponseBody::Complete(_) => panic!("a stream was expected"),
    }
}

/// Waits until `n` operations are settled in the ledger.
pub(super) async fn settled_operations(rig: &Rig, n: i64) {
    for _ in 0..500 {
        if rig.stack.in_state("settled").await >= n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("{n} operations were not settled in time");
}

pub(super) fn written(rig: &Rig) -> Vec<litellm_ports::billing::SettleItem> {
    rig.settled.lock().unwrap().clone()
}

pub(super) fn basis_of(item: &litellm_ports::billing::SettleItem) -> SettlementBasis {
    match item.event {
        BillingEvent::Settle { basis } => basis,
        other => panic!("not a settlement: {other:?}"),
    }
}

pub(super) fn evidence_of(item: &litellm_ports::billing::SettleItem) -> PartialEvidence {
    serde_json::from_value(item.evidence.clone().expect("evidence is saved")).unwrap()
}

pub(super) fn usage_of(item: &litellm_ports::billing::SettleItem) -> Usage {
    match &item.usage_detail {
        UsageDetail::Llm { usage, .. } => usage.clone(),
        other => panic!("not a model call: {other:?}"),
    }
}

pub(super) fn tokens(text: &str) -> u64 {
    TiktokenTokenizer::new(Encoding::O200kBase)
        .unwrap()
        .count(text)
        .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stream_completes_and_settles_before_the_terminator() {
    bounded(async {
        let mut rig = Rig::open("stream_ok", Setup::default()).await;
        let deployment = stubbed(&mut rig, "streamed").await;
        let response = rig.call(streamed("streamed"), &[]).await.unwrap();
        assert_eq!(response.status, 200);
        assert_eq!(
            response.headers.response_cost, None,
            "the cost of a stream is not known at its start"
        );
        assert_eq!(response.headers.model_group, "streamed");
        assert_eq!(response.headers.deployment, Some(deployment));
        let mut body = body_of(response);
        let mut seen = Vec::new();
        while let Some(next) = frame(&mut body).await {
            if next == DONE {
                assert_eq!(
                    rig.stack.in_state("settled").await,
                    1,
                    "the terminator follows the confirmed settlement"
                );
            }
            seen.push(next);
        }
        assert_eq!(seen.last().map(String::as_str), Some(DONE));
        assert!(seen.iter().any(|frame| frame.contains("hello")));
        let items = written(&rig);
        assert_eq!(items.len(), 1);
        assert_eq!(basis_of(&items[0]), SettlementBasis::Authoritative);
        assert_eq!(items[0].cost.total, expected_cost(&rig));
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        let metrics = rig.metrics.render();
        assert!(
            metrics.contains(r#"provider="stubchat",status_class="2xx"} 1"#),
            "{metrics}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn post_commit_failure_never_sends_done() {
    bounded(async {
        let mut rig = Rig::open("stream_cut_upstream", Setup::default()).await;
        stubbed(&mut rig, "cut").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            delta(json!({"content": "Hello world"})),
            Scripted::Fail(overloaded()),
        ]);
        let response = rig.call(streamed("cut"), &[]).await.unwrap();
        assert_eq!(
            response.status, 200,
            "the status cannot change after the commit"
        );
        let frames = all_frames(body_of(response)).await;
        assert!(!frames.iter().any(|frame| frame == DONE), "{frames:?}");
        let last = frames.last().unwrap();
        let payload: Value =
            serde_json::from_str(last.strip_prefix("data: ").unwrap().trim_end()).unwrap();
        assert_eq!(payload["error"]["type"], "server_error");
        assert_eq!(payload["error"]["code"], "upstream_overloaded");
        assert!(frames.iter().any(|frame| frame.contains("Hello world")));
        let items = written(&rig);
        assert_eq!(items.len(), 1);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        let evidence = evidence_of(&items[0]);
        assert_eq!(evidence.reason, PartialReason::StreamInterrupted);
        assert_eq!(evidence.forwarded_output, tokens("Hello world"));
        assert_eq!(rig.stack.in_state("uncertain").await, 0);
        settled_operations(&rig, 1).await;
        rig.close().await;
    })
    .await;
}

#[test]
fn post_commit_failure_messages_writes_error_event() {
    let error = AppError::Upstream(overloaded());
    let frames = post_commit_error_frames(Protocol::Messages, &error);
    assert_eq!(frames.len(), 1);
    let frame = text(&frames[0]);
    let (head, data) = frame.split_once('\n').unwrap();
    assert_eq!(head, "event: error");
    let payload: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap().trim()).unwrap();
    assert_eq!(payload["type"], "error");
    assert_eq!(payload["error"]["type"], "overloaded_error");
    assert!(frame.ends_with("\n\n"));
}

#[test]
fn post_commit_failure_responses_writes_response_failed() {
    let error = AppError::Upstream(overloaded());
    let frames = post_commit_error_frames(Protocol::Responses, &error);
    assert_eq!(frames.len(), 1);
    let frame = text(&frames[0]);
    let (head, data) = frame.split_once('\n').unwrap();
    assert_eq!(head, "event: response.failed");
    let payload: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap().trim()).unwrap();
    assert_eq!(payload["type"], "response.failed");
    assert_eq!(payload["response"]["status"], "failed");
    assert_eq!(payload["response"]["error"]["code"], "upstream_overloaded");
}

#[test]
fn chat_error_frame_is_one_data_line_and_no_done() {
    let frames = post_commit_error_frames(Protocol::Chat, &AppError::PluginAborted);
    assert_eq!(frames.len(), 1);
    let frame = text(&frames[0]);
    assert!(frame.starts_with("data: {\"error\":"), "{frame}");
    assert!(frame.ends_with("\n\n"));
    assert!(!frame.contains("event:"));
    assert!(!frames.iter().any(|f| text(f) == DONE));
}

fn chat_chunk(delta: Value) -> chat::Chunk {
    serde_json::from_value(json!({
        "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": delta}],
    }))
    .unwrap()
}

fn message_event(value: Value) -> messages::StreamEvent {
    serde_json::from_value(value).unwrap()
}

fn message_start() -> messages::StreamEvent {
    message_event(json!({
        "type": "message_start",
        "message": {"id": "m", "type": "message", "role": "assistant", "model": "claude",
                    "content": [], "stop_reason": null,
                    "usage": {"input_tokens": 25, "output_tokens": 1}},
    }))
}

fn text_delta(text: &str) -> messages::StreamEvent {
    message_event(json!({
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": text},
    }))
}

#[test]
fn pre_commit_failure_retries() {
    let mut committer = Committer::<MessagesEndpoint>::new(CommitBuffer::default());
    assert!(matches!(committer.push(message_start()), Release::Held));
    assert!(matches!(
        committer.push(message_event(json!({"type": "ping"}))),
        Release::Held
    ));
    assert!(!committer.committed());
    assert!(
        !committer.fail(),
        "the client has seen nothing, the attempt can be retried"
    );
    assert!(
        !committer.committed(),
        "a failure before the commit point can be retried"
    );
}

#[test]
fn pre_commit_meta_events_are_dropped_on_retry() {
    let mut failed = Committer::<MessagesEndpoint>::new(CommitBuffer::default());
    failed.push(message_start());
    failed.push(message_event(json!({"type": "ping"})));
    assert_eq!(failed.held(), 2);
    assert!(!failed.fail());
    assert_eq!(
        failed.held(),
        0,
        "the failed attempt's metadata is discarded"
    );
    assert!(
        failed.finish().is_empty(),
        "nothing of the failed attempt can still be sent"
    );

    let mut retry = Committer::<MessagesEndpoint>::new(CommitBuffer::default());
    assert!(matches!(retry.push(message_start()), Release::Held));
    let Release::Emit(opening) = retry.push(text_delta("hi")) else {
        panic!("the first content event commits");
    };
    assert_eq!(
        opening.len(),
        2,
        "this attempt's metadata, then its content"
    );
    assert!(retry.committed());
}

#[test]
fn committed_stream_forwards_every_later_event_and_failure_reports_the_commit() {
    let mut committer = Committer::<ChatEndpoint>::new(CommitBuffer::default());
    assert!(matches!(
        committer.push(chat_chunk(json!({"role": "assistant", "content": ""}))),
        Release::Held
    ));
    let Release::Emit(opening) = committer.push(chat_chunk(json!({"content": "a"}))) else {
        panic!("content commits");
    };
    assert_eq!(opening.len(), 2);
    assert!(matches!(
        committer.push(chat_chunk(json!({}))),
        Release::Emit(rest) if rest.len() == 1
    ));
    assert!(committer.fail(), "the client has seen the stream");
}

#[test]
fn a_stream_without_content_flushes_what_it_held() {
    let mut committer = Committer::<ChatEndpoint>::new(CommitBuffer::default());
    committer.push(chat_chunk(json!({"role": "assistant", "content": ""})));
    let held = committer.finish();
    assert_eq!(held.len(), 1);
    assert!(committer.committed());
}

#[test]
fn only_a_content_bearing_chunk_commits_a_chat_stream() {
    for meta in [
        json!({"role": "assistant"}),
        json!({"role": "assistant", "content": ""}),
        json!({}),
    ] {
        let mut committer = Committer::<ChatEndpoint>::new(CommitBuffer::default());
        assert!(matches!(committer.push(chat_chunk(meta)), Release::Held));
        assert!(!committer.committed());
    }
    for content in [
        json!({"content": "x"}),
        json!({"reasoning_content": "x"}),
        json!({"refusal": "x"}),
        json!({"tool_calls": [{"index": 0, "id": "t", "type": "function",
                               "function": {"name": "f", "arguments": ""}}]}),
    ] {
        let mut committer = Committer::<ChatEndpoint>::new(CommitBuffer::default());
        assert!(matches!(
            committer.push(chat_chunk(content)),
            Release::Emit(_)
        ));
        assert!(committer.committed());
    }
}

#[test]
fn a_messages_ping_does_not_commit_but_a_delta_does() {
    let mut committer = Committer::<MessagesEndpoint>::new(CommitBuffer::default());
    for event in [
        message_start(),
        message_event(json!({"type": "ping"})),
        message_event(json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "text", "text": ""},
        })),
    ] {
        assert!(matches!(committer.push(event), Release::Held));
    }
    assert!(matches!(committer.push(text_delta("x")), Release::Emit(_)));
}

#[test]
fn usage_chunks_are_stripped_only_when_nothing_else_rides_on_them() {
    let usage_only: chat::Chunk = serde_json::from_value(json!({
        "id": "c", "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    }))
    .unwrap();
    assert!(strip_usage_chunk(usage_only).is_none());
    let riding: chat::Chunk = serde_json::from_value(json!({
        "id": "c", "choices": [{"index": 0, "delta": {"content": "x"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    }))
    .unwrap();
    let kept = strip_usage_chunk(riding).unwrap();
    assert_eq!(kept.choices.len(), 1);
    assert!(serde_json::to_value(&kept).unwrap().get("usage").is_none());
    let plain = chat_chunk(json!({"content": "x"}));
    assert!(strip_usage_chunk(plain).is_some());
}

#[test]
fn injecting_usage_reports_what_the_client_asked() {
    let mut asked: chat::Request = serde_json::from_value(json!({
        "model": "m", "messages": [], "stream": true,
        "stream_options": {"include_usage": true, "other": 1},
    }))
    .unwrap();
    assert!(inject_include_usage(&mut asked));
    let mut silent: chat::Request =
        serde_json::from_value(json!({"model": "m", "messages": [], "stream": true})).unwrap();
    assert!(!inject_include_usage(&mut silent));
    let options = silent.stream_options.unwrap();
    assert_eq!(options.include_usage, Some(true));
    let mut declined: chat::Request = serde_json::from_value(json!({
        "model": "m", "messages": [], "stream": true, "stream_options": {"include_usage": false},
    }))
    .unwrap();
    assert!(!inject_include_usage(&mut declined));
    assert_eq!(declined.stream_options.unwrap().include_usage, Some(true));
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn include_usage_injected_and_stripped() {
    bounded(async {
        let mut rig = Rig::open("stream_usage", Setup::default()).await;
        stubbed(&mut rig, "usage").await;
        let silent = all_frames(body_of(rig.call(streamed("usage"), &[]).await.unwrap())).await;
        assert!(
            !silent.iter().any(|frame| frame.contains("\"usage\"")),
            "the client did not ask for usage: {silent:?}"
        );
        let mut asking = streamed("usage");
        asking["stream_options"] = json!({"include_usage": true});
        let asked = all_frames(body_of(rig.call(asking, &[]).await.unwrap())).await;
        assert!(
            asked.iter().any(|frame| frame.contains("\"usage\"")),
            "the client asked for usage: {asked:?}"
        );
        let seen = rig.stub.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        for request in &seen {
            assert_eq!(
                request
                    .stream_options
                    .as_ref()
                    .and_then(|o| o.include_usage),
                Some(true),
                "the upstream is always asked for usage"
            );
        }
        rig.stub
            .stream_options
            .store(false, std::sync::atomic::Ordering::SeqCst);
        rig.publish().await;
        all_frames(body_of(rig.call(streamed("usage"), &[]).await.unwrap())).await;
        let last = rig.stub.seen.lock().unwrap().last().cloned().unwrap();
        assert!(
            last.stream_options.is_none(),
            "a deployment that does not take stream_options is not given it"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stream_disconnect_settles_partial_evidence() {
    bounded(async {
        let mut rig = Rig::open("stream_disconnect", Setup::default()).await;
        stubbed(&mut rig, "gone").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            delta(json!({"content": "Hello world"})),
            Scripted::Stall,
        ]);
        let inbound = rig.inbound(streamed("gone"), &[]);
        let cancel = inbound.cancel.clone();
        let response = rig.pipe.run(inbound).await.unwrap();
        let mut body = body_of(response);
        frame(&mut body).await.unwrap();
        assert!(frame(&mut body).await.unwrap().contains("Hello world"));
        cancel.cancel();
        assert_eq!(
            frame(&mut body).await,
            None,
            "the stream is over for a client that left"
        );
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(items.len(), 1);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        let evidence = evidence_of(&items[0]);
        assert_eq!(evidence.reason, PartialReason::ClientCancelled);
        assert_eq!(evidence.safety_factor, SafetyFactor::DEFAULT);
        let forwarded = tokens("Hello world");
        assert_eq!(evidence.forwarded_output, forwarded);
        let plan = rig.plans.lock().unwrap()[0].clone();
        let usage = usage_of(&items[0]);
        assert_eq!(
            usage.input_uncached, plan.input.uncached,
            "the admitted prompt, none was reported"
        );
        assert_eq!(
            usage.output_text,
            (forwarded * 12).div_ceil(10),
            "forwarded output times the safety factor, rounded up"
        );
        assert!(items[0].cost.total > litellm_domain::money::Money::ZERO);
        assert_eq!(rig.stack.in_state("uncertain").await, 0);
        assert_eq!(
            rig.stub.dropped.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "the upstream stream was dropped"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn dropping_the_body_is_a_disconnect() {
    bounded(async {
        let mut rig = Rig::open("stream_drop_body", Setup::default()).await;
        stubbed(&mut rig, "dropped").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"content": "Hello world"})),
            Scripted::Stall,
        ]);
        let response = rig.call(streamed("dropped"), &[]).await.unwrap();
        let mut body = body_of(response);
        assert!(frame(&mut body).await.unwrap().contains("Hello world"));
        drop(body);
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(
            evidence_of(&items[0]).reason,
            PartialReason::ClientCancelled
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_client_that_leaves_before_the_commit_point_is_charged_the_input_only() {
    bounded(async {
        let mut rig = Rig::open("stream_leave_early", Setup::default()).await;
        stubbed(&mut rig, "early").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            Scripted::Stall,
        ]);
        let inbound = rig.inbound(streamed("early"), &[]);
        let cancel = inbound.cancel.clone();
        let stub = std::sync::Arc::clone(&rig.stub);
        let leaver = async move {
            while stub.calls.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
            cancel.cancel();
        };
        let (result, ()) = tokio::join!(rig.pipe.run(inbound), leaver);
        assert!(matches!(result, Err(AppError::Cancelled)), "{result:?}");
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(items.len(), 1);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(evidence_of(&items[0]).forwarded_output, 0);
        let plan = rig.plans.lock().unwrap()[0].clone();
        let usage = usage_of(&items[0]);
        assert_eq!(usage.output_text, 0);
        assert_eq!(usage.input_uncached, plan.input.uncached);
        assert_eq!(rig.stack.in_state("uncertain").await, 0);
        assert_eq!(
            rig.stub.dropped.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pre_commit_failure_is_retried_and_the_client_sees_only_the_second_attempt() {
    bounded(async {
        let mut rig = Rig::open("stream_retry", Setup::default()).await;
        stubbed_with(&mut rig, "retried", quick(|_| {}), 2).await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            Scripted::Chunk(json!({
                "id": "first-attempt", "object": "chat.completion.chunk", "created": 1,
                "model": "stub",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}],
            })),
            Scripted::Fail(overloaded()),
        ]);
        let response = rig.call(streamed("retried"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(
            !frames.iter().any(|frame| frame.contains("first-attempt")),
            "{frames:?}"
        );
        assert!(frames.iter().any(|frame| frame.contains("hello")));
        assert_eq!(frames.last().map(String::as_str), Some(DONE));
        assert_eq!(rig.stub.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        let items = written(&rig);
        assert_eq!(items.len(), 2, "the failed attempt and the served one");
        assert_eq!(
            basis_of(&items[0]),
            SettlementBasis::Unknown,
            "a 529 after the send cannot prove that nothing was generated"
        );
        assert_eq!(basis_of(&items[1]), SettlementBasis::Authoritative);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stream_without_reported_usage_settles_on_the_estimate_of_what_was_sent() {
    bounded(async {
        let mut rig = Rig::open("stream_estimated", Setup::default()).await;
        stubbed(&mut rig, "estimated").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"content": "Hello world"})),
            finish(),
            Scripted::Usage(Usage::estimated()),
        ]);
        let frames = all_frames(body_of(rig.call(streamed("estimated"), &[]).await.unwrap())).await;
        assert_eq!(frames.last().map(String::as_str), Some(DONE));
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::ContractEstimated);
        let usage = usage_of(&items[0]);
        let plan = rig.plans.lock().unwrap()[0].clone();
        assert_eq!(usage.input_uncached, plan.input.uncached);
        assert_eq!(usage.output_text, tokens("Hello world"));
        assert!(items[0].cost.total > litellm_domain::money::Money::ZERO);
        rig.close().await;
    })
    .await;
}

struct ChunkGate;

impl Plugin for ChunkGate {
    fn id(&self) -> &str {
        "chunk-gate"
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            on_stream_chunk: true,
            ..HookSet::default()
        }
    }

    fn on_stream_chunk<'a>(
        &'a self,
        _: &'a CallContextView,
        chunk: &'a mut ChunkView,
    ) -> BoxFuture<'a, PluginResult> {
        let blocked = chunk.data.windows(6).any(|window| window == b"secret");
        Box::pin(std::future::ready(Ok(if blocked {
            PluginOutcome::Reject {
                status: 451,
                code: "chunk_blocked".to_owned(),
                message: "no".to_owned(),
                detail: None,
            }
        } else {
            PluginOutcome::Continue
        })))
    }
}

fn gate(requires_full_response: bool) -> PluginBinding {
    PluginBinding {
        plugin: std::sync::Arc::new(ChunkGate),
        failure_mode: FailureMode::FailClosed,
        timeout: Duration::from_secs(5),
        mode: PluginMode::Blocking,
        requires_full_response,
        full_buffer_limit: requires_full_response.then_some(1024),
        during: Default::default(),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_chunk_a_plugin_rejects_never_reaches_the_client() {
    bounded(async {
        let mut rig =
            Rig::open_full("stream_gate", Setup::default(), false, vec![gate(false)]).await;
        stubbed(&mut rig, "gated").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            delta(json!({"content": "fine"})),
            delta(json!({"content": "the secret sauce"})),
            delta(json!({"content": "after"})),
            finish(),
            Scripted::Usage(rig.stub.usage.clone()),
        ]);
        let response = rig.call(streamed("gated"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(frames.iter().any(|frame| frame.contains("fine")));
        assert!(
            !frames
                .iter()
                .any(|frame| frame.contains("secret") || frame.contains("after")),
            "{frames:?}"
        );
        assert!(!frames.iter().any(|frame| frame == DONE));
        assert!(frames.last().unwrap().contains("chunk_blocked"));
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(evidence_of(&items[0]).reason, PartialReason::PluginAborted);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_plugin_that_needs_the_whole_response_refuses_a_stream_but_not_a_call() {
    bounded(async {
        let mut rig =
            Rig::open_full("stream_full", Setup::default(), false, vec![gate(true)]).await;
        stubbed(&mut rig, "whole").await;
        let refused = rig.call(streamed("whole"), &[]).await;
        assert!(
            matches!(refused, Err(AppError::InvalidRequest { .. })),
            "{refused:?}"
        );
        assert_eq!(rig.stack.operations().await, 0, "refused before admission");
        let plain = rig.call(super::rig::chat("whole"), &[]).await;
        assert!(plain.is_ok(), "{plain:?}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn keepalive_lines_keep_a_silent_stream_open() {
    bounded(async {
        let mut rig = Rig::open("stream_keepalive", Setup::default()).await;
        stubbed_with(
            &mut rig,
            "beat",
            quick(|r| {
                r.flags.insert(GroupFlag::ClientKeepalive);
            }),
            1,
        )
        .await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(vec![delta(json!({"content": "a"})), Scripted::Stall]);
        let started = tokio::time::Instant::now();
        let response = rig
            .call(streamed("beat"), &[("x-litellm-keepalive-seconds", "1")])
            .await
            .unwrap();
        let mut body = body_of(response);
        assert!(frame(&mut body).await.unwrap().contains("\"a\""));
        assert_eq!(frame(&mut body).await.as_deref(), Some(KEEPALIVE));
        let waited = started.elapsed();
        assert!(waited >= Duration::from_millis(900), "{waited:?}");
        assert!(waited < Duration::from_secs(5), "{waited:?}");
        drop(body);
        settled_operations(&rig, 1).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn no_keepalive_lines_unless_the_client_asked() {
    bounded(async {
        let mut rig = Rig::open("stream_no_keepalive", Setup::default()).await;
        stubbed(&mut rig, "quiet").await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(vec![delta(json!({"content": "a"})), Scripted::Stall]);
        let response = rig.call(streamed("quiet"), &[]).await.unwrap();
        let mut body = body_of(response);
        frame(&mut body).await.unwrap();
        let silence = tokio::time::timeout(Duration::from_millis(1500), body.next()).await;
        assert!(
            silence.is_err(),
            "nothing is sent to a client that did not ask: {silence:?}"
        );
        drop(body);
        settled_operations(&rig, 1).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn signatures_in_a_stream_carry_the_provenance_of_the_family_that_issued_them() {
    bounded(async {
        let mut rig = Rig::open("stream_signature", Setup::default()).await;
        stubbed(&mut rig, "thinking").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"thinking_blocks": [
                {"type": "thinking", "thinking": "hm", "signature": "SIGNATURE-1"}]})),
            finish(),
            usage_chunk(10, 20),
            Scripted::Usage(rig.stub.usage.clone()),
        ]);
        let frames = all_frames(body_of(rig.call(streamed("thinking"), &[]).await.unwrap())).await;
        let signed = frames
            .iter()
            .find(|frame| frame.contains("SIGNATURE-1"))
            .unwrap();
        assert!(signed.contains("\"signature\":\"lcp1:"), "{signed}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn streams_neither_read_nor_write_the_cache_and_serve_a_mock_without_upstream() {
    bounded(async {
        let mut rig = Rig::open("stream_cache", Setup::default()).await;
        stubbed(&mut rig, "cached").await;
        rig.call(super::rig::chat("cached"), &[]).await.unwrap();
        assert!(rig.cache_slot.lock().unwrap().is_some());
        rig.cache_reuse
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let lookups = rig.cache_seen.lock().unwrap().len();
        let frames = all_frames(body_of(rig.call(streamed("cached"), &[]).await.unwrap())).await;
        assert!(frames.iter().any(|frame| frame.contains("hello")));
        assert_eq!(
            rig.stub.calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the stream went to the upstream although a result is cached"
        );
        assert_eq!(
            rig.cache_seen.lock().unwrap().len(),
            lookups,
            "no lookup for a stream"
        );
        assert!(
            rig.cache_slot
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|entry| entry.body["choices"][0]["message"]["content"] == "original"),
            "the cached entry is still the complete response"
        );
        let mut mocked = streamed("cached");
        mocked["litellm"] = json!({"mock": {"response": "hi"}});
        rig.caps
            .0
            .lock()
            .unwrap()
            .insert(litellm_domain::controls::rules::Capability::Mock);
        let frames = all_frames(body_of(rig.call(mocked, &[]).await.unwrap())).await;
        assert!(
            frames.iter().any(|frame| frame.contains("\"hi\"")),
            "{frames:?}"
        );
        assert_eq!(
            rig.stub.calls.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "a mock never reaches the upstream"
        );
        rig.close().await;
    })
    .await;
}

fn state_of(buffer: &CommitBuffer, order: u64) -> AttemptState {
    if buffer.committed() {
        AttemptState::Committed { order }
    } else {
        AttemptState::Buffering
    }
}

#[test]
fn hedge_first_past_commit_wins() {
    let mut slow = CommitBuffer::default();
    let mut fast = CommitBuffer::default();
    slow.push(EventKind::Meta);
    fast.push(EventKind::Meta);
    assert_eq!(
        Hedge::winner(&[state_of(&slow, 0), state_of(&fast, 0)]),
        None,
        "nobody has committed yet"
    );
    fast.push(EventKind::Content);
    let states = [state_of(&slow, 1), state_of(&fast, 1)];
    assert_eq!(Hedge::winner(&states), Some(1));
    assert_eq!(Hedge::losers_to_cancel(&states), vec![0]);
    slow.push(EventKind::Content);
    let both = [
        AttemptState::Committed { order: 2 },
        AttemptState::Committed { order: 1 },
    ];
    assert_eq!(Hedge::winner(&both), Some(1), "the earlier commit wins");
    assert_eq!(
        Hedge::losers_to_cancel(&both),
        vec![0],
        "the later one is cancelled too"
    );
    let failed = [
        AttemptState::Failed,
        AttemptState::Committed { order: 3 },
        AttemptState::Buffering,
    ];
    assert_eq!(Hedge::winner(&failed), Some(1));
    assert_eq!(
        Hedge::losers_to_cancel(&failed),
        vec![2],
        "a failed attempt has nothing left to cancel"
    );
    assert!(Hedge::losers_to_cancel(&[AttemptState::Buffering]).is_empty());
}

#[test]
fn a_finish_reason_chunk_does_not_end_a_chat_stream() {
    let mut committer = Committer::<ChatEndpoint>::new(CommitBuffer::default());
    assert!(matches!(
        committer.push(chat_chunk(json!({"content": "a"}))),
        Release::Emit(_)
    ));
    let finish: chat::Chunk = serde_json::from_value(json!({
        "id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }))
    .unwrap();
    assert!(matches!(committer.push(finish), Release::Emit(_)));
    let usage: chat::Chunk = serde_json::from_value(json!({
        "id": "c", "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    }))
    .unwrap();
    assert!(
        matches!(committer.push(usage), Release::Emit(chunks) if chunks.len() == 1),
        "the usage chunk follows the finish chunk and must still be sent"
    );
}

fn completions_chunk(value: Value) -> completions::Chunk {
    serde_json::from_value(value).unwrap()
}

#[test]
fn messages_endpoint_reads_what_the_commit_point_and_the_ledger_need() {
    assert_eq!(MessagesEndpoint::observed_input(&message_start()), Some(25));
    assert_eq!(MessagesEndpoint::observed_input(&text_delta("x")), None);
    let mut out = String::new();
    let deltas = [
        json!({"type": "text_delta", "text": "Hello"}),
        json!({"type": "input_json_delta", "partial_json": "{\"a\""}),
        json!({"type": "thinking_delta", "thinking": "hm"}),
        json!({"type": "signature_delta", "signature": "NOT-OUTPUT"}),
    ];
    for delta in deltas {
        let event =
            message_event(json!({"type": "content_block_delta", "index": 0, "delta": delta}));
        MessagesEndpoint::generated_text(&event, &mut out);
    }
    assert_eq!(out, "Hello{\"a\"hm");
    let named = [
        (message_start(), "message_start"),
        (message_event(json!({"type": "ping"})), "ping"),
        (text_delta("x"), "content_block_delta"),
        (
            message_event(json!({"type": "message_stop"})),
            "message_stop",
        ),
        (
            message_event(json!({"type": "future_event", "x": 1})),
            "future_event",
        ),
    ];
    for (event, name) in named {
        assert_eq!(MessagesEndpoint::event_name(&event).as_deref(), Some(name));
    }
    let kinds = [
        (json!({"type": "ping"}), EventKind::Meta),
        (
            json!({"type": "content_block_stop", "index": 0}),
            EventKind::Meta,
        ),
        (
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
            EventKind::Usage,
        ),
        (json!({"type": "message_stop"}), EventKind::Terminal),
        (json!({"type": "future_event"}), EventKind::Meta),
        (
            json!({"type": "error", "error": {"type": "overloaded_error", "message": "x"}}),
            EventKind::Error,
        ),
    ];
    for (event, kind) in kinds {
        assert_eq!(MessagesEndpoint::kind(&message_event(event)), kind);
    }
    assert!(MessagesEndpoint::DONE.is_none());
    assert_eq!(ChatEndpoint::DONE, Some(&b"data: [DONE]\n\n"[..]));
}

#[test]
fn chat_endpoint_counts_text_reasoning_and_tool_arguments_as_output() {
    let chunk = chat_chunk(json!({
        "content": "a", "refusal": "b", "reasoning_content": "c",
        "tool_calls": [{"index": 0, "function": {"name": "f", "arguments": "{}"}}],
    }));
    let mut out = String::new();
    ChatEndpoint::generated_text(&chunk, &mut out);
    assert_eq!(out, "abcf{}");
    assert_eq!(ChatEndpoint::observed_input(&chunk), None);
    assert!(ChatEndpoint::event_name(&chunk).is_none());
}

#[test]
fn completions_endpoint_commits_on_text_and_strips_the_usage_it_asked_for() {
    let text = completions_chunk(json!({
        "id": "c", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": "ab", "index": 0}],
    }));
    assert_eq!(CompletionsEndpoint::kind(&text), EventKind::Content);
    let mut out = String::new();
    CompletionsEndpoint::generated_text(&text, &mut out);
    assert_eq!(out, "ab");
    let finish = completions_chunk(json!({
        "id": "c", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": "", "index": 0, "finish_reason": "stop"}],
    }));
    assert_eq!(
        CompletionsEndpoint::kind(&finish),
        EventKind::Meta,
        "a finish chunk is followed by the usage chunk"
    );
    let usage = completions_chunk(json!({
        "id": "c", "object": "text_completion", "created": 1, "model": "m", "choices": [],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    }));
    assert_eq!(CompletionsEndpoint::kind(&usage), EventKind::Usage);
    assert!(CompletionsEndpoint::strip_usage(usage).is_none());
    let riding = completions_chunk(json!({
        "id": "c", "object": "text_completion", "created": 1, "model": "m",
        "choices": [{"text": "ab", "index": 0}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    }));
    let kept = CompletionsEndpoint::strip_usage(riding).unwrap();
    assert!(kept.usage.is_none());
    assert_eq!(kept.choices.len(), 1);
    let mut request: completions::Request =
        serde_json::from_value(json!({"model": "m", "prompt": "p", "stream": true})).unwrap();
    assert!(!CompletionsEndpoint::requested_usage(&request));
    CompletionsEndpoint::inject_usage(&mut request);
    assert!(CompletionsEndpoint::requested_usage(&request));
    assert_eq!(CompletionsEndpoint::DONE, Some(&b"data: [DONE]\n\n"[..]));
}

#[test]
fn error_endings_follow_the_class_of_the_failure() {
    let class = |class| {
        AppError::Upstream(UpstreamError {
            class,
            status: None,
            provider_code: None,
            retry_after: None,
            sent: true,
        })
    };
    let payload = |protocol, error: &AppError| -> Value {
        let frames = post_commit_error_frames(protocol, error);
        let frame = text(&frames[0]);
        let data = frame
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .unwrap();
        serde_json::from_str(data).unwrap()
    };
    let limited = class(UpstreamErrorClass::RateLimited);
    assert_eq!(
        payload(Protocol::Chat, &limited)["error"]["type"],
        "rate_limit_error"
    );
    assert_eq!(
        payload(Protocol::Messages, &limited)["error"]["type"],
        "rate_limit_error"
    );
    let bad = class(UpstreamErrorClass::ContextWindow);
    assert_eq!(
        payload(Protocol::Chat, &bad)["error"]["type"],
        "invalid_request_error"
    );
    assert_eq!(
        payload(Protocol::Messages, &bad)["error"]["type"],
        "invalid_request_error"
    );
    let down = class(UpstreamErrorClass::Connection);
    assert_eq!(
        payload(Protocol::Chat, &down)["error"]["type"],
        "server_error"
    );
    assert_eq!(
        payload(Protocol::Messages, &down)["error"]["type"],
        "api_error"
    );
    let unconfirmed = AppError::SettlementUncertain;
    assert_eq!(
        payload(Protocol::Chat, &unconfirmed)["error"]["code"],
        "settlement_uncertain"
    );
    let unavailable = AppError::SettlementUnavailable;
    assert_eq!(
        payload(Protocol::Chat, &unavailable)["error"]["code"],
        "settlement_unavailable"
    );
    let rejected = AppError::Plugin(litellm_app::plugins::PluginRejection::Rejected {
        plugin_id: "p".to_owned(),
        status: 451,
        code: "blocked".to_owned(),
        message: "never shown".to_owned(),
        detail: None,
    });
    let shown = payload(Protocol::Chat, &rejected);
    assert_eq!(shown["error"]["code"], "blocked");
    assert!(!shown.to_string().contains("never shown"));
    let internal = AppError::Internal("a detail of the gateway");
    let hidden = payload(Protocol::Chat, &internal);
    assert_eq!(hidden["error"]["code"], "internal_error");
    assert!(!hidden.to_string().contains("detail"));
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stream_without_content_still_delivers_its_metadata_and_ends() {
    bounded(async {
        let mut rig = Rig::open("stream_no_content", Setup::default()).await;
        stubbed(&mut rig, "empty").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            finish(),
            Scripted::Usage(rig.stub.usage.clone()),
        ]);
        let frames = all_frames(body_of(rig.call(streamed("empty"), &[]).await.unwrap())).await;
        assert_eq!(frames.len(), 3, "{frames:?}");
        assert!(frames[0].contains("\"role\":\"assistant\""));
        assert!(frames[1].contains("finish_reason"));
        assert_eq!(frames[2], DONE);
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(vec![Scripted::Usage(rig.stub.usage.clone())]);
        let none = all_frames(body_of(rig.call(streamed("empty"), &[]).await.unwrap())).await;
        assert_eq!(
            none,
            vec![DONE.to_owned()],
            "an upstream with no events is an empty stream"
        );
        let items = written(&rig);
        assert_eq!(items.len(), 2);
        assert!(
            items
                .iter()
                .all(|item| basis_of(item) == SettlementBasis::Authoritative)
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stream_whose_settlement_is_not_confirmed_ends_in_an_error_and_not_in_done() {
    bounded(async {
        let mut rig = Rig::open("stream_unconfirmed", Setup::default()).await;
        stubbed(&mut rig, "unconfirmed").await;
        rig.settle_retries
            .store(10, std::sync::atomic::Ordering::SeqCst);
        let response = rig.call(streamed("unconfirmed"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(frames.iter().any(|frame| frame.contains("hello")));
        assert!(!frames.iter().any(|frame| frame == DONE), "{frames:?}");
        assert!(frames.last().unwrap().contains("settlement_unavailable"));
        rig.close().await;
    })
    .await;
}

struct SlowGate;

impl Plugin for SlowGate {
    fn id(&self) -> &str {
        "slow-gate"
    }

    fn hooks(&self) -> HookSet {
        HookSet {
            during_call: true,
            ..HookSet::default()
        }
    }

    fn during_call<'a>(&'a self, _: &'a CallContextView) -> BoxFuture<'a, PluginResult> {
        Box::pin(async {
            tokio::time::sleep(Duration::from_millis(400)).await;
            Ok(PluginOutcome::Reject {
                status: 451,
                code: "during_blocked".to_owned(),
                message: "no".to_owned(),
                detail: None,
            })
        })
    }
}

fn slow_gate() -> PluginBinding {
    PluginBinding {
        plugin: std::sync::Arc::new(SlowGate),
        failure_mode: FailureMode::FailClosed,
        timeout: Duration::from_secs(5),
        mode: PluginMode::Blocking,
        requires_full_response: false,
        full_buffer_limit: None,
        during: Default::default(),
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_blocking_check_that_rejects_after_the_commit_point_ends_the_stream_with_an_error() {
    bounded(async {
        let mut rig = Rig::open_full(
            "stream_during_after",
            Setup::default(),
            false,
            vec![slow_gate()],
        )
        .await;
        stubbed(&mut rig, "checked").await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(vec![delta(json!({"content": "a"})), Scripted::Stall]);
        let response = rig.call(streamed("checked"), &[]).await.unwrap();
        assert_eq!(response.status, 200);
        let frames = all_frames(body_of(response)).await;
        assert!(frames[0].contains("\"a\""));
        assert!(
            frames.last().unwrap().contains("during_blocked"),
            "{frames:?}"
        );
        assert!(!frames.iter().any(|frame| frame == DONE));
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(evidence_of(&items[0]).reason, PartialReason::PluginAborted);
        assert_eq!(
            rig.stub.dropped.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_blocking_check_that_rejects_before_the_commit_point_is_the_error_of_the_call() {
    bounded(async {
        let mut rig = Rig::open_full(
            "stream_during_before",
            Setup::default(),
            false,
            vec![slow_gate()],
        )
        .await;
        stubbed(&mut rig, "checked").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            Scripted::Stall,
        ]);
        let refused = rig.call(streamed("checked"), &[]).await;
        assert!(
            matches!(
                &refused,
                Err(AppError::Plugin(litellm_app::plugins::PluginRejection::Rejected { code, .. }))
                    if code == "during_blocked"
            ),
            "{refused:?}"
        );
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(evidence_of(&items[0]).reason, PartialReason::PluginAborted);
        assert_eq!(evidence_of(&items[0]).forwarded_output, 0);
        rig.close().await;
    })
    .await;
}

async fn idle_in_flight(rig: &Rig, deployment: DeploymentId) {
    for _ in 0..500 {
        if rig.svc.router.in_flight(deployment) == 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the attempt is still counted in flight");
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_upstream_is_dropped_before_the_settlement_begins() {
    bounded(async {
        let mut rig = Rig::open("stream_drop_order", Setup::default()).await;
        stubbed(&mut rig, "ordered").await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"content": "Hello world"})),
            Scripted::Stall,
        ]);
        let inbound = rig.inbound(streamed("ordered"), &[]);
        let cancel = inbound.cancel.clone();
        let mut body = body_of(rig.pipe.run(inbound).await.unwrap());
        frame(&mut body).await.unwrap();
        cancel.cancel();
        assert_eq!(frame(&mut body).await, None);
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"content": "x"})),
            Scripted::Fail(overloaded()),
        ]);
        all_frames(body_of(rig.call(streamed("ordered"), &[]).await.unwrap())).await;
        all_frames(body_of(rig.call(streamed("ordered"), &[]).await.unwrap())).await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"role": "assistant", "content": ""})),
            Scripted::Stall,
        ]);
        let inbound = rig.inbound(streamed("ordered"), &[]);
        let cancel = inbound.cancel.clone();
        let stub = std::sync::Arc::clone(&rig.stub);
        let leaver = async move {
            while stub.calls.load(std::sync::atomic::Ordering::SeqCst) < 4 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
            cancel.cancel();
        };
        let (left, ()) = tokio::join!(rig.pipe.run(inbound), leaver);
        assert!(matches!(left, Err(AppError::Cancelled)));
        settled_operations(&rig, 4).await;
        let at_settle = rig.dropped_at_settle.lock().unwrap().clone();
        assert_eq!(
            at_settle,
            vec![1, 2, 3, 4],
            "cut by the client, cut by the upstream, completed, left before the commit point: \
             the upstream stream is dropped before each settlement starts"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_client_that_stops_reading_does_not_hold_the_call() {
    bounded(async {
        let mut rig = Rig::open_timed(
            "stream_write_stall",
            Setup::default(),
            false,
            Vec::new(),
            Duration::from_millis(300),
        )
        .await;
        stubbed(&mut rig, "stalled").await;
        let mut script: Vec<Scripted> = (0..100)
            .map(|n| delta(json!({"content": format!("t{n} ")})))
            .collect();
        script.push(Scripted::Stall);
        rig.stub.scripts.lock().unwrap().push_back(script);
        let response = rig.call(streamed("stalled"), &[]).await.unwrap();
        let held_open = body_of(response);
        settled_operations(&rig, 1).await;
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(
            evidence_of(&items[0]).reason,
            PartialReason::ClientCancelled
        );
        assert_eq!(
            rig.stub.dropped.load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        drop(held_open);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn keepalive_below_the_floor_is_refused() {
    bounded(async {
        let mut rig = Rig::open("stream_keepalive_floor", Setup::default()).await;
        stubbed_with(
            &mut rig,
            "floor",
            quick(|r| {
                r.flags.insert(GroupFlag::ClientKeepalive);
            }),
            1,
        )
        .await;
        for value in ["0", "0.001", "0.5"] {
            let refused = rig
                .call(streamed("floor"), &[("x-litellm-keepalive-seconds", value)])
                .await;
            assert!(
                matches!(
                    &refused,
                    Err(AppError::Control(
                        litellm_domain::controls::ControlError::Invalid { .. }
                    ))
                ),
                "{value}: {refused:?}"
            );
        }
        let mut in_body = streamed("floor");
        in_body["litellm"] = json!({"keepalive_seconds": 0});
        assert!(matches!(
            rig.call(in_body, &[]).await,
            Err(AppError::Control(
                litellm_domain::controls::ControlError::Invalid { .. }
            ))
        ));
        assert_eq!(rig.stack.operations().await, 0, "refused before admission");
        let accepted = rig
            .call(streamed("floor"), &[("x-litellm-keepalive-seconds", "1")])
            .await;
        all_frames(body_of(accepted.unwrap())).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn in_flight_is_released_when_a_stream_ends_is_cut_or_dropped() {
    bounded(async {
        let mut rig = Rig::open("stream_in_flight", Setup::default()).await;
        let deployment = stubbed(&mut rig, "counted").await;
        let router = std::sync::Arc::clone(&rig.svc.router);
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(vec![delta(json!({"content": "a"})), Scripted::Stall]);
        let inbound = rig.inbound(streamed("counted"), &[]);
        let cancel = inbound.cancel.clone();
        let mut body = body_of(rig.pipe.run(inbound).await.unwrap());
        frame(&mut body).await.unwrap();
        assert_eq!(
            router.in_flight(deployment),
            1,
            "counted while the stream runs"
        );
        cancel.cancel();
        idle_in_flight(&rig, deployment).await;

        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(vec![delta(json!({"content": "a"})), Scripted::Stall]);
        let body = body_of(rig.call(streamed("counted"), &[]).await.unwrap());
        drop(body);
        idle_in_flight(&rig, deployment).await;

        all_frames(body_of(rig.call(streamed("counted"), &[]).await.unwrap())).await;
        idle_in_flight(&rig, deployment).await;

        rig.stub.scripts.lock().unwrap().push_back(vec![
            delta(json!({"content": "a"})),
            Scripted::Fail(overloaded()),
        ]);
        all_frames(body_of(rig.call(streamed("counted"), &[]).await.unwrap())).await;
        idle_in_flight(&rig, deployment).await;
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_blocking_check_still_running_at_the_end_of_the_stream_is_awaited_before_done() {
    bounded(async {
        let mut rig = Rig::open_full(
            "stream_during_end",
            Setup::default(),
            false,
            vec![slow_gate()],
        )
        .await;
        stubbed(&mut rig, "checked").await;
        let frames = all_frames(body_of(rig.call(streamed("checked"), &[]).await.unwrap())).await;
        assert!(frames.iter().any(|frame| frame.contains("hello")));
        assert!(!frames.iter().any(|frame| frame == DONE), "{frames:?}");
        assert!(frames.last().unwrap().contains("during_blocked"));
        let items = written(&rig);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(evidence_of(&items[0]).reason, PartialReason::PluginAborted);
        rig.close().await;
    })
    .await;
}

pub(super) fn error_event() -> Scripted {
    Scripted::Chunk(json!({
        "type": "error",
        "error": {"type": "overloaded_error", "message": "Overloaded"},
    }))
}

pub(super) fn start_event(id: &str) -> Scripted {
    Scripted::Chunk(json!({
        "type": "message_start",
        "message": {"id": id, "type": "message", "role": "assistant", "model": "claude",
                    "content": [], "stop_reason": null,
                    "usage": {"input_tokens": 25, "output_tokens": 1}},
    }))
}

pub(super) fn delta_event(text: &str) -> Scripted {
    Scripted::Chunk(json!({
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": text},
    }))
}

async fn messages_group(rig: &mut Rig, name: &str, count: usize) {
    let group = rig.group(name, ModelGroupKind::Exact, quick(|_| {})).await;
    for _ in 0..count {
        rig.deployment(group, STUB_MESSAGES, closed_base(), PRICED_MODEL)
            .await;
    }
    rig.publish().await;
}

pub(super) async fn messages_stream(rig: &Rig, model: &str) -> ClientStream {
    let body = json!({
        "model": model, "max_tokens": 64, "stream": true,
        "messages": [{"role": "user", "content": "hi"}],
    });
    let response = rig
        .pipeline::<MessagesEndpoint>()
        .run(rig.inbound(body, &[]))
        .await
        .unwrap();
    match response.body {
        ResponseBody::Stream(body) => body,
        ResponseBody::Complete(_) => panic!("a stream was expected"),
    }
}

#[test]
fn an_in_band_error_event_fails_the_committer_before_and_after_the_commit() {
    let mut early = Committer::<MessagesEndpoint>::new(CommitBuffer::default());
    assert!(matches!(early.push(message_start()), Release::Held));
    assert!(matches!(
        early.push(message_event(json!({
            "type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"},
        }))),
        Release::Failed { committed: false }
    ));
    let mut late = Committer::<MessagesEndpoint>::new(CommitBuffer::default());
    assert!(matches!(late.push(text_delta("hi")), Release::Emit(_)));
    assert!(matches!(
        late.push(message_event(json!({
            "type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"},
        }))),
        Release::Failed { committed: true }
    ));
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_in_band_error_before_the_commit_point_is_a_retryable_failure() {
    bounded(async {
        let mut rig = Rig::open("stream_inband_early", Setup::default()).await;
        messages_group(&mut rig, "claude-ish", 2).await;
        rig.stub_messages.scripts.lock().unwrap().extend([
            vec![start_event("first-attempt"), error_event()],
            vec![
                start_event("second-attempt"),
                delta_event("second"),
                Scripted::Chunk(json!({"type": "message_stop"})),
            ],
        ]);
        let frames = all_frames(messages_stream(&rig, "claude-ish").await).await;
        assert!(
            !frames.iter().any(|frame| frame.contains("first-attempt")),
            "{frames:?}"
        );
        assert!(frames.iter().any(|frame| frame.contains("second")));
        assert!(!frames.iter().any(|frame| frame.contains("event: error")));
        assert_eq!(
            rig.stub_messages
                .calls
                .load(std::sync::atomic::Ordering::SeqCst),
            2
        );
        let items = written(&rig);
        assert_eq!(items.len(), 2, "the failed attempt and the served one");
        assert_eq!(
            basis_of(&items[0]),
            SettlementBasis::Unknown,
            "the failed attempt is a failure, not a stream that ended"
        );
        assert_ne!(basis_of(&items[1]), SettlementBasis::PartialEvidence);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_in_band_error_after_the_commit_point_ends_the_stream_in_an_error() {
    bounded(async {
        let mut rig = Rig::open("stream_inband_late", Setup::default()).await;
        messages_group(&mut rig, "claude-ish", 1).await;
        rig.stub_messages.scripts.lock().unwrap().push_back(vec![
            start_event("only-attempt"),
            delta_event("Hello world"),
            error_event(),
            delta_event("never sent"),
        ]);
        let frames = all_frames(messages_stream(&rig, "claude-ish").await).await;
        assert!(frames.iter().any(|frame| frame.contains("Hello world")));
        assert!(!frames.iter().any(|frame| frame.contains("never sent")));
        let last = frames.last().unwrap();
        assert!(last.starts_with("event: error\n"), "{frames:?}");
        assert!(last.contains("\"type\":\"overloaded_error\""), "{last}");
        let items = written(&rig);
        assert_eq!(items.len(), 1);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        let evidence = evidence_of(&items[0]);
        assert_eq!(evidence.reason, PartialReason::StreamInterrupted);
        assert_eq!(evidence.forwarded_output, tokens("Hello world"));
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_in_band_error_is_classified_by_its_event_type() {
    bounded(async {
        let mut rig = Rig::open("stream_inband_class", Setup::default()).await;
        for (index, (kind, wire)) in [
            ("overloaded_error", "overloaded_error"),
            ("rate_limit_error", "rate_limit_error"),
            ("api_error", "api_error"),
            ("invalid_request_error", "api_error"),
        ]
        .into_iter()
        .enumerate()
        {
            let model = format!("claude-{index}");
            messages_group(&mut rig, &model, 1).await;
            rig.stub_messages.scripts.lock().unwrap().push_back(vec![
                start_event("only-attempt"),
                delta_event("Hello world"),
                Scripted::Chunk(json!({
                    "type": "error", "error": {"type": kind, "message": "upstream said so"},
                })),
            ]);
            let frames = all_frames(messages_stream(&rig, &model).await).await;
            let last = frames.last().unwrap();
            assert!(
                last.contains(&format!("\"type\":\"{wire}\"")),
                "{kind}: {last}"
            );
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_committed_stream_runs_on_the_service_task_tracker() {
    bounded(async {
        let mut rig = Rig::open("stream_tracked", Setup::default()).await;
        stubbed(&mut rig, "tracked").await;
        let tasks = rig.svc.tasks.clone();
        assert_eq!(tasks.len(), 0);
        let response = rig.call(streamed("tracked"), &[]).await.unwrap();
        assert_eq!(
            tasks.len(),
            1,
            "shutdown waits for the settlement behind a stream"
        );
        let frames = all_frames(body_of(response)).await;
        assert_eq!(frames.last().map(String::as_str), Some(DONE));
        tasks.close();
        tokio::time::timeout(Duration::from_secs(5), tasks.wait())
            .await
            .expect("the tracker drains once the stream ended");
    })
    .await;
}

fn out_of_band_usage() -> Usage {
    Usage {
        input_uncached: 7,
        cache_read: 2,
        output_text: 5,
        output_reasoning: 3,
        usage_source: litellm_domain::usage::UsageSource::Upstream,
        ..Usage::estimated()
    }
}

fn answer_without_usage_chunk(usage: Usage) -> Vec<Scripted> {
    vec![
        delta(json!({"role": "assistant", "content": ""})),
        delta(json!({"content": "hello"})),
        finish(),
        Scripted::Usage(usage),
    ]
}

fn asking(group: &str) -> Value {
    let mut body = streamed(group);
    body["stream_options"] = json!({"include_usage": true});
    body
}

fn usage_frames(frames: &[String]) -> Vec<&String> {
    frames
        .iter()
        .filter(|frame| frame.contains("\"usage\""))
        .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn out_of_band_usage_becomes_the_client_usage_chunk() {
    bounded(async {
        let mut rig = Rig::open("stream_usage_synthesized", Setup::default()).await;
        stubbed(&mut rig, "synth").await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(answer_without_usage_chunk(out_of_band_usage()));
        let frames = all_frames(body_of(rig.call(asking("synth"), &[]).await.unwrap())).await;
        let carrying = usage_frames(&frames);
        assert_eq!(carrying.len(), 1, "{frames:?}");
        let chunk: Value = serde_json::from_str(
            carrying[0]
                .trim_start_matches("data: ")
                .trim_end_matches('\n'),
        )
        .unwrap();
        assert_eq!(chunk["choices"], json!([]), "{chunk}");
        assert_eq!(chunk["id"], "stub-1", "the stream's own identity: {chunk}");
        assert_eq!(chunk["model"], "stub", "{chunk}");
        assert_eq!(chunk["usage"]["prompt_tokens"], 9, "{chunk}");
        assert_eq!(chunk["usage"]["completion_tokens"], 8, "{chunk}");
        assert_eq!(chunk["usage"]["total_tokens"], 17, "{chunk}");
        assert_eq!(chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
        assert_eq!(
            chunk["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
        let at = frames
            .iter()
            .position(|frame| frame == carrying[0])
            .unwrap();
        assert!(
            frames[..at]
                .iter()
                .any(|frame| frame.contains("finish_reason")),
            "the usage chunk follows the finish chunk: {frames:?}"
        );
        assert_eq!(frames.last().map(String::as_str), Some(DONE), "{frames:?}");
        settled_operations(&rig, 1).await;
        let settled = usage_of(&written(&rig)[0]);
        assert_eq!(
            (
                settled.input_uncached + settled.cache_read,
                settled.output_text + settled.output_reasoning
            ),
            (9, 8),
            "the client's figure is the ledger's"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn no_usage_chunk_for_a_client_that_did_not_ask() {
    bounded(async {
        let mut rig = Rig::open("stream_usage_not_asked", Setup::default()).await;
        stubbed(&mut rig, "quiet").await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(answer_without_usage_chunk(out_of_band_usage()));
        let frames = all_frames(body_of(rig.call(streamed("quiet"), &[]).await.unwrap())).await;
        assert!(usage_frames(&frames).is_empty(), "{frames:?}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_upstream_usage_chunk_is_not_doubled() {
    bounded(async {
        let mut rig = Rig::open("stream_usage_not_doubled", Setup::default()).await;
        stubbed(&mut rig, "once").await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(super::rig::default_script(&out_of_band_usage()));
        let frames = all_frames(body_of(rig.call(asking("once"), &[]).await.unwrap())).await;
        assert_eq!(usage_frames(&frames).len(), 1, "{frames:?}");
        rig.close().await;
    })
    .await;
}
