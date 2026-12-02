//! Mid-stream continuation (plan Task 22b; design §8.3, D46): a stream cut after the client has
//! seen plain text goes on at another deployment with the text already written as an assistant
//! prefill. The cases check this repository's eligibility wiring, candidate choice, accounting
//! and stitching.
//!
//! D2 exception (plan E-T21-1 ruling, extended to streams by the control side): where a case
//! needs the first stream to be cut at a chosen point or the continuation to answer with chosen
//! chunks, the upstream is the typed `StubChat` / `StubMessages` of `rig`. Their chunks serve
//! only to drive this repository's stitching, settlement and control flow and imitate no
//! provider's bytes. What the continuation request carries is read from a `FaultProxy` in front
//! of a real compat adapter. Real-byte stream replays are Part B.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::StreamExt;

use litellm_app::inference::{
    CallEndpoint, ChatEndpoint, ClientStream, MessagesEndpoint, Seam, SeamOutput,
};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::billing::{BillingEvent, PartialReason, SettlementBasis};
use litellm_domain::controls::rules::Capability;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::continuation::DeltaFacts;
use litellm_domain::router::policy::RoutingPolicy;
use litellm_domain::router::policy::{ClientCredentials, ClientCredentialsMode, DeploymentParams};
use litellm_test_suite::faults::{Fault, FaultProxy};
use litellm_test_suite::tenant::GroupPolicy;
use rust_decimal::prelude::ToPrimitive;
use serde_json::{Value, json};

use super::metrics::{close, group_labels, has_series, series_labels, tokens_series, value_of};
use super::rig::{
    Edit, Rig, STUB, STUB_MESSAGES, Scripted, base_of, binding, closed_base, closed_port,
    usage_chunk,
};
use super::stream::{
    DONE, all_frames, basis_of, body_of, evidence_of, messages_stream, overloaded, quick,
    settled_operations, streamed, tokens, usage_of, written,
};
use crate::app::admission::e2e::{Setup, policy, rates};
use crate::support::bounded;

const PREFILL_MODEL: &str = "anthropic.claude-3-5-haiku-20241022-v1:0";
const NO_PREFILL_MODEL: &str = "gpt-4o";
const MESSAGES_MODEL: &str = "anthropic.claude-3-5-haiku-20241022-v1:0";

fn continuing(edit: impl FnOnce(&mut RoutingPolicy)) -> GroupPolicy {
    quick(|routing| {
        routing.mid_stream_continuation = true;
        edit(routing);
    })
}

async fn stub_group(
    rig: &Rig,
    name: &str,
    policy: GroupPolicy,
    count: usize,
    model: &str,
) -> ModelGroupId {
    let group = rig.group(name, ModelGroupKind::Exact, policy).await;
    for _ in 0..count {
        rig.deployment(group, STUB, closed_base(), model).await;
    }
    group
}

fn piece(id: &str, created: u64, delta: Value) -> Scripted {
    Scripted::Chunk(json!({
        "id": id, "object": "chat.completion.chunk", "created": created, "model": "stub",
        "choices": [{"index": 0, "delta": delta}],
    }))
}

fn cut_after(text: &str) -> Vec<Scripted> {
    vec![
        piece("stub-1", 1, json!({"role": "assistant", "content": ""})),
        piece("stub-1", 1, json!({"content": text})),
        Scripted::Fail(overloaded()),
    ]
}

fn answer(parts: &[&str], prompt: u64, completion: u64) -> Vec<Scripted> {
    let mut script = vec![piece(
        "cont-9",
        99,
        json!({"role": "assistant", "content": ""}),
    )];
    script.extend(
        parts
            .iter()
            .map(|part| piece("cont-9", 99, json!({"content": part}))),
    );
    script.push(Scripted::Chunk(json!({
        "id": "cont-9", "object": "chat.completion.chunk", "created": 99, "model": "stub",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    })));
    script.push(usage_chunk(prompt, completion));
    script.push(Scripted::Usage(litellm_domain::usage::Usage {
        input_uncached: prompt,
        output_text: completion,
        ..litellm_domain::usage::Usage::default()
    }));
    script
}

fn payloads(frames: &[String]) -> Vec<Value> {
    frames
        .iter()
        .filter(|frame| frame.as_str() != DONE)
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str(data.trim_end()).ok())
        .collect()
}

fn text_of(payloads: &[Value]) -> String {
    payloads
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect()
}

fn ends_in_error(frames: &[String]) -> bool {
    !frames.iter().any(|frame| frame == DONE)
        && frames
            .last()
            .is_some_and(|last| last.contains("upstream_overloaded"))
}

#[test]
fn seam_drops_prefill_echo() {
    let mut seam = Seam::new("Hello world");
    assert_eq!(seam.accept("Hel"), SeamOutput::Hold);
    assert_eq!(seam.accept("lo wor"), SeamOutput::Hold);
    assert_eq!(seam.accept("ld"), SeamOutput::Emit(String::new()));
    assert_eq!(seam.accept("!"), SeamOutput::Emit("!".to_owned()));
    assert_eq!(seam.accept(" Bye"), SeamOutput::Emit(" Bye".to_owned()));
    assert_eq!(seam.flush(), "");
}

#[test]
fn seam_keeps_a_continuation_that_does_not_echo() {
    let mut seam = Seam::new("Hello wor");
    assert_eq!(seam.accept("ld"), SeamOutput::Emit("ld".to_owned()));
}

#[test]
fn seam_drops_resent_trailing_whitespace() {
    let mut seam = Seam::new("Hi ");
    assert_eq!(seam.accept(" there"), SeamOutput::Emit("there".to_owned()));
    let mut split = Seam::new("Hi  ");
    assert_eq!(split.accept(" "), SeamOutput::Hold);
    assert_eq!(split.accept(" x"), SeamOutput::Emit("x".to_owned()));
}

#[test]
fn seam_flush_returns_what_a_finished_stream_left_held() {
    let mut seam = Seam::new("Hello wor");
    assert_eq!(seam.accept("Hel"), SeamOutput::Hold);
    assert_eq!(seam.flush(), "Hel");
    assert_eq!(seam.flush(), "");
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stitched_stream_keeps_first_id_created_and_single_role() {
    bounded(async {
        let mut rig = Rig::open("cont_stitch", Setup::default()).await;
        stub_group(&rig, "stitched", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello wor"), answer(&["Hello wor", "ld"], 30, 5)]);
        let response = rig.call(streamed("stitched"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        let chunks = payloads(&frames);
        assert!(
            chunks
                .iter()
                .all(|chunk| chunk["id"] == "stub-1" && chunk["created"] == 1),
            "{frames:?}"
        );
        let roles = chunks
            .iter()
            .filter(|chunk| chunk["choices"][0]["delta"]["role"] == "assistant")
            .count();
        assert_eq!(roles, 1, "{frames:?}");
        assert_eq!(text_of(&chunks), "Hello world", "{frames:?}");
        assert_eq!(frames.last().map(String::as_str), Some(DONE));
        assert!(!frames.iter().any(|frame| frame.contains("\"error\"")));
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 2);
        let items = written(&rig);
        assert_eq!(items.len(), 2);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(basis_of(&items[1]), SettlementBasis::Authoritative);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn usage_chunk_sums_both_attempts() {
    bounded(async {
        let mut rig = Rig::open("cont_usage", Setup::default()).await;
        stub_group(&rig, "summed", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello wor"), answer(&["Hello wor", "ld"], 30, 5)]);
        let mut body = streamed("summed");
        body["stream_options"] = json!({"include_usage": true});
        let response = rig.call(body, &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        let items = written(&rig);
        assert_eq!(items.len(), 2);
        let first = usage_of(&items[0]);
        let last = usage_of(&items[1]);
        let prompt = first.prompt_total().unwrap() + last.prompt_total().unwrap();
        let output = first.output_text + first.output_reasoning + last.output_text;
        let chunks = payloads(&frames);
        let usage: Vec<&Value> = chunks
            .iter()
            .map(|chunk| &chunk["usage"])
            .filter(|usage| usage.is_object())
            .collect();
        assert_eq!(usage.len(), 1, "{frames:?}");
        assert_eq!(usage[0]["prompt_tokens"], prompt);
        assert_eq!(usage[0]["completion_tokens"], output);
        assert_eq!(usage[0]["total_tokens"], prompt + output);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn continuation_request_carries_prefill() {
    bounded(async {
        let mut rig = Rig::open("cont_prefill", Setup::default()).await;
        let proxy = FaultProxy::start(
            format!("127.0.0.1:{}", closed_port()).parse().unwrap(),
            Fault::CaptureThenReset,
        )
        .await
        .unwrap();
        let second = rig
            .group("second", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(
            second,
            "mistral",
            base_of(proxy.addr()),
            "mistral-code-latest",
        )
        .await;
        stub_group(
            &rig,
            "first",
            continuing(|routing| routing.fallbacks.generic = vec![second]),
            1,
            PREFILL_MODEL,
        )
        .await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(cut_after("Hello wor"));
        let response = rig.call(streamed("first"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        let captured = proxy.captured_requests();
        assert_eq!(captured.len(), 1, "one continuation request");
        let head_end = captured[0]
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .unwrap()
            + 4;
        let sent: Value = serde_json::from_slice(&captured[0][head_end..]).unwrap();
        let messages = sent["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(
            messages[1],
            json!({"role": "assistant", "content": "Hello wor", "prefix": true})
        );
        let plans = rig.plans.lock().unwrap().clone();
        assert_eq!(plans.len(), 2, "the first admission and the continuation's");
        assert_eq!(
            plans[1].max_output,
            plans[0].max_output - tokens("Hello wor"),
            "the bound is the tightened cap less what was written"
        );
        assert_eq!(sent["max_tokens"], plans[1].max_output);
        assert_eq!(sent["stream"], true);
        assert!(sent.get("litellm").is_none(), "{sent}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn continuation_is_a_new_operation() {
    bounded(async {
        let mut rig = Rig::open("cont_new_op", Setup::default()).await;
        stub_group(&rig, "twice", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello wor"), answer(&["Hello wor", "ld"], 30, 5)]);
        let response = rig.call(streamed("twice"), &[]).await.unwrap();
        let request = response.headers.request_id;
        all_frames(body_of(response)).await;
        let items = written(&rig);
        assert_eq!(items.len(), 2);
        assert_ne!(items[0].op, items[1].op);
        assert_eq!(rig.attempts(request).await, (2, 1));
        let evidence = evidence_of(&items[0]);
        assert_eq!(evidence.reason, PartialReason::StreamInterrupted);
        assert_eq!(evidence.forwarded_output, tokens("Hello wor"));
        let plans = rig.plans.lock().unwrap().clone();
        assert_eq!(plans[1].ops[0].key.attempt_index, 1);
        let events = rig.events().await;
        assert_eq!(events.len(), 2);
        let decision = events[1].routing_decision.clone().unwrap();
        assert_eq!(decision["fallback"], true);
        assert_eq!(decision["attempt"], 1);
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn continuation_admission_rejected_ends_in_protocol_error() {
    bounded(async {
        let mut rig = Rig::open(
            "cont_admission",
            Setup {
                team_policy: Some(policy(None, Some(rates(Some(1), None, None)))),
                ..Setup::default()
            },
        )
        .await;
        stub_group(&rig, "limited", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(cut_after("Hello wor"));
        let response = rig.call(streamed("limited"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(rig.plans.lock().unwrap().len(), 2, "the continuation asked");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        let items = written(&rig);
        assert_eq!(items.len(), 1);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn continuation_skips_targets_without_prefill() {
    bounded(async {
        let mut rig = Rig::open("cont_no_prefill", Setup::default()).await;
        let second = stub_group(&rig, "second", quick(|_| {}), 1, NO_PREFILL_MODEL).await;
        stub_group(
            &rig,
            "first",
            continuing(|routing| routing.fallbacks.generic = vec![second]),
            1,
            PREFILL_MODEL,
        )
        .await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(cut_after("Hello wor"));
        let response = rig.call(streamed("first"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "the target the catalog does not list for prefill is not called"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn bridged_target_must_support_prefill() {
    bounded(async {
        let mut rig = Rig::open("cont_bridged", Setup::default()).await;
        let group = rig
            .group("mixed", ModelGroupKind::Exact, continuing(|_| {}))
            .await;
        rig.deployment(group, STUB, closed_base(), PREFILL_MODEL)
            .await;
        rig.deployment(group, STUB_MESSAGES, closed_base(), MESSAGES_MODEL)
            .await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(cut_after("Hello wor"));
        let response = rig.call(streamed("mixed"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(
            rig.stub_messages.calls.load(Ordering::SeqCst),
            0,
            "a chat stream is not continued through a bridge to a messages-only target"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn continuation_never_leaves_authorized_groups() {
    bounded(async {
        let mut rig = Rig::open("cont_unauthorized", Setup::default()).await;
        let hidden = rig
            .group_granted("hidden", ModelGroupKind::Exact, quick(|_| {}), false)
            .await;
        rig.deployment(hidden, STUB, closed_base(), PREFILL_MODEL)
            .await;
        stub_group(
            &rig,
            "visible",
            continuing(|routing| routing.fallbacks.generic = vec![hidden]),
            1,
            PREFILL_MODEL,
        )
        .await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello wor"), answer(&["Hello wor", "ld"], 30, 5)]);
        let response = rig.call(streamed("visible"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "the group the caller may not use never serves a continuation"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn continuation_is_off_unless_the_group_enables_it() {
    bounded(async {
        let mut rig = Rig::open("cont_off", Setup::default()).await;
        stub_group(&rig, "plain", quick(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(cut_after("Hello wor"));
        let response = rig.call(streamed("plain"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn content_other_than_plain_text_is_not_continued() {
    bounded(async {
        let mut rig = Rig::open("cont_tool", Setup::default()).await;
        stub_group(&rig, "tooled", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            piece(
                "stub-1",
                1,
                json!({"role": "assistant", "content": "Hello wor"}),
            ),
            piece(
                "stub-1",
                1,
                json!({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                       "function": {"name": "f", "arguments": "{"}}]}),
            ),
            Scripted::Fail(overloaded()),
        ]);
        let response = rig.call(streamed("tooled"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_request_that_constrains_the_output_is_not_continued() {
    bounded(async {
        let mut rig = Rig::open("cont_constrained", Setup::default()).await;
        stub_group(&rig, "strict", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        let bodies = [
            json!({"response_format": {"type": "json_object"}}),
            json!({"n": 2}),
            json!({"tool_choice": "required",
                   "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}),
            json!({"litellm": {"response": {"merge_reasoning": true}}}),
        ];
        for extra in bodies {
            let before = rig.stub.calls.load(Ordering::SeqCst);
            rig.stub
                .scripts
                .lock()
                .unwrap()
                .push_back(cut_after("Hello wor"));
            let mut body = streamed("strict");
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let response = rig.call(body, &[]).await.unwrap();
            let frames = all_frames(body_of(response)).await;
            assert!(ends_in_error(&frames), "{extra}: {frames:?}");
            assert_eq!(rig.stub.calls.load(Ordering::SeqCst), before + 1, "{extra}");
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_blocking_post_call_plugin_disables_continuation() {
    bounded(async {
        let mut rig = Rig::open_full(
            "cont_plugin",
            Setup::default(),
            false,
            vec![binding(Edit::RewriteAnswer)],
        )
        .await;
        stub_group(&rig, "guarded", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(cut_after("Hello wor"));
        let response = rig.call(streamed("guarded"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_spent_output_cap_is_not_continued() {
    bounded(async {
        let mut rig = Rig::open("cont_cap", Setup::default()).await;
        stub_group(&rig, "capped", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .push_back(cut_after("Hello wor"));
        let mut body = streamed("capped");
        body["max_tokens"] = json!(2);
        let response = rig.call(body, &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn continued_response_is_not_cached() {
    bounded(async {
        let mut rig = Rig::open("cont_cache", Setup::default()).await;
        stub_group(&rig, "uncached", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.cache_reuse.store(true, Ordering::SeqCst);
        rig.stub.scripts.lock().unwrap().extend([
            cut_after("Hello wor"),
            answer(&["Hello wor", "ld"], 30, 5),
            answer(&["again"], 30, 2),
        ]);
        let first = rig.call(streamed("uncached"), &[]).await.unwrap();
        all_frames(body_of(first)).await;
        assert!(rig.cache_slot.lock().unwrap().is_none());
        let second = rig.call(streamed("uncached"), &[]).await.unwrap();
        let frames = all_frames(body_of(second)).await;
        assert!(text_of(&payloads(&frames)).contains("again"), "{frames:?}");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 3);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn continuation_stitched_responses_are_not_written() {
    bounded(async {
        let mut rig = Rig::open("cont_semantic", Setup::default()).await;
        let embedding = rig.semantic_embedder().await;
        let mut policy = continuing(|_| {});
        policy.cache = super::semantic::semantic_cache_policy(embedding);
        stub_group(&rig, "uncached", policy, 2, PREFILL_MODEL).await;
        rig.publish().await;
        let store = Arc::new(litellm_test_suite::semantic_store::MemStore::default());
        rig.install_semantic(
            Arc::clone(&store) as Arc<dyn litellm_ports::semantic_cache::SemanticStore>
        );
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello wor"), answer(&["Hello wor", "ld"], 30, 5)]);
        let stitched = rig
            .call(super::semantic::ask("uncached", "5", true), &[])
            .await
            .unwrap();
        let frames = all_frames(body_of(stitched)).await;
        assert!(
            text_of(&payloads(&frames)).contains("Hello world"),
            "{frames:?}"
        );
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            2,
            "the call was continued"
        );
        assert_eq!(store.count(), 0, "the stitched result is not written");
        assert_eq!(
            rig.stub_embed.calls.load(Ordering::SeqCst),
            0,
            "a streamed call is never embedded"
        );

        let plain = rig
            .call(super::semantic::ask("uncached", "5", false), &[])
            .await
            .unwrap();
        assert!(matches!(
            plain.body,
            litellm_app::inference::ResponseBody::Complete(_)
        ));
        assert_eq!(
            store.count(),
            1,
            "the same group does write the result of a call that was not stitched"
        );
        rig.close().await;
    })
    .await;
}

fn text_block_start() -> Scripted {
    Scripted::Chunk(json!({
        "type": "content_block_start", "index": 0,
        "content_block": {"type": "text", "text": ""},
    }))
}

fn messages_delta(text: &str) -> Scripted {
    Scripted::Chunk(json!({
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": text},
    }))
}

fn message_start(id: &str) -> Scripted {
    Scripted::Chunk(json!({
        "type": "message_start",
        "message": {"id": id, "type": "message", "role": "assistant", "model": "claude",
                    "content": [], "stop_reason": null,
                    "usage": {"input_tokens": 25, "output_tokens": 1}},
    }))
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn messages_continuation_stitches_one_message() {
    bounded(async {
        let mut rig = Rig::open("cont_messages", Setup::default()).await;
        let group = rig
            .group("claude-ish", ModelGroupKind::Exact, continuing(|_| {}))
            .await;
        for _ in 0..2 {
            rig.deployment(group, STUB_MESSAGES, closed_base(), MESSAGES_MODEL)
                .await;
        }
        rig.publish().await;
        rig.stub_messages.scripts.lock().unwrap().extend([
            vec![
                message_start("first"),
                text_block_start(),
                messages_delta("Hello "),
                messages_delta("wor"),
                super::stream::error_event(),
            ],
            vec![
                message_start("second"),
                text_block_start(),
                messages_delta("Hello wor"),
                messages_delta("ld"),
                Scripted::Chunk(json!({"type": "content_block_stop", "index": 0})),
                Scripted::Chunk(json!({
                    "type": "message_delta", "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 5},
                })),
                Scripted::Chunk(json!({"type": "message_stop"})),
            ],
        ]);
        let frames = all_frames(messages_stream(&rig, "claude-ish").await).await;
        let joined = frames.join("");
        assert_eq!(
            joined.matches("event: message_start").count(),
            1,
            "{joined}"
        );
        assert!(!joined.contains("second"), "{joined}");
        assert_eq!(joined.matches("event: content_block_start").count(), 1);
        assert!(!joined.contains("event: error"), "{joined}");
        assert!(
            joined.trim_end().ends_with("\"type\":\"message_stop\"}"),
            "{joined}"
        );
        let text: String = frames
            .iter()
            .filter(|frame| frame.contains("text_delta"))
            .filter_map(|frame| frame.split("data: ").nth(1))
            .filter_map(|data| serde_json::from_str::<Value>(data.trim_end()).ok())
            .filter_map(|event| event["delta"]["text"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(text, "Hello world");
        let seen = rig.stub_messages.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        let last = seen[1].messages.last().unwrap();
        assert_eq!(last.role, "assistant");
        assert_eq!(last.content.get(), "\"Hello wor\"");
        assert!(seen[1].max_tokens < seen[0].max_tokens);
        let items = written(&rig);
        assert_eq!(items.len(), 2);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        rig.close().await;
    })
    .await;
}

fn cut_again(text: &str) -> Vec<Scripted> {
    vec![
        piece("cont-9", 99, json!({"role": "assistant", "content": ""})),
        piece("cont-9", 99, json!({"content": text})),
        Scripted::Fail(overloaded()),
    ]
}

fn refused() -> litellm_ports::provider::UpstreamError {
    litellm_ports::provider::UpstreamError {
        class: litellm_domain::router::UpstreamErrorClass::Connection,
        status: None,
        provider_code: None,
        retry_after: None,
        sent: false,
    }
}

async fn calls_reach(rig: &Rig, calls: usize) {
    for _ in 0..200 {
        if rig.stub.calls.load(Ordering::SeqCst) >= calls {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the upstream was not called {calls} times in time");
}

fn partial_items(rig: &Rig) -> usize {
    written(rig)
        .iter()
        .filter(|item| basis_of(item) == SettlementBasis::PartialEvidence)
        .count()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stream_is_continued_at_most_twice() {
    bounded(async {
        let mut rig = Rig::open("cont_limit", Setup::default()).await;
        stub_group(&rig, "again", continuing(|_| {}), 4, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub.scripts.lock().unwrap().extend([
            cut_after("a b"),
            cut_again("c"),
            cut_again("d"),
            answer(&["never"], 30, 2),
        ]);
        let response = rig.call(streamed("again"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(text_of(&payloads(&frames)), "a bcd");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 3);
        let items = written(&rig);
        assert_eq!(items.len(), 3);
        assert_eq!(partial_items(&rig), 3, "every cut attempt is settled");
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_cut_deployment_is_not_returned_to() {
    bounded(async {
        let mut rig = Rig::open("cont_pingpong", Setup::default()).await;
        stub_group(&rig, "pair", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub.scripts.lock().unwrap().extend([
            cut_after("a b"),
            cut_again("c"),
            answer(&["x"], 30, 2),
        ]);
        let response = rig.call(streamed("pair"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            2,
            "the deployment the stream was first cut on is not tried again"
        );
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_spent_request_budget_is_not_continued() {
    bounded(async {
        let mut rig = Rig::open("cont_budget", Setup::default()).await;
        let policy = continuing(|routing| {
            routing.timeouts.timeouts.ttft = Duration::from_millis(300);
            routing.timeouts.max_retries = 0;
        });
        stub_group(&rig, "slow", policy, 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub.scripts.lock().unwrap().push_back(vec![
            piece("stub-1", 1, json!({"role": "assistant", "content": ""})),
            piece("stub-1", 1, json!({"content": "Hello wor"})),
            Scripted::Pause(Duration::from_millis(600)),
            Scripted::Fail(overloaded()),
        ]);
        let response = rig.call(streamed("slow"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "a stream that outlived the request budget is not continued"
        );
        assert_eq!(rig.plans.lock().unwrap().len(), 1);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_continuation_that_fails_before_its_commit_point_is_settled_and_the_next_one_tried() {
    bounded(async {
        let mut rig = Rig::open("cont_precommit", Setup::default()).await;
        stub_group(&rig, "three", continuing(|_| {}), 3, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub.scripts.lock().unwrap().extend([
            cut_after("Hello wor"),
            vec![Scripted::Fail(refused())],
            answer(&["Hello wor", "ld"], 30, 5),
        ]);
        let response = rig.call(streamed("three"), &[]).await.unwrap();
        let request = response.headers.request_id;
        let frames = all_frames(body_of(response)).await;
        assert!(frames.iter().any(|frame| frame == DONE), "{frames:?}");
        assert_eq!(text_of(&payloads(&frames)), "Hello world");
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 3);
        let items = written(&rig);
        assert_eq!(items.len(), 3);
        assert_eq!(basis_of(&items[0]), SettlementBasis::PartialEvidence);
        assert!(
            matches!(items[1].event, BillingEvent::SettleNotInvoked),
            "a continuation that never reached the upstream is its own operation, not invoked: {:?}",
            items[1].event
        );
        assert_eq!(basis_of(&items[2]), SettlementBasis::Authoritative);
        assert_ne!(items[1].op, items[2].op);
        assert_eq!(rig.attempts(request).await, (3, 2));
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn text_the_seam_holds_goes_out_before_the_finish_chunk() {
    bounded(async {
        let mut rig = Rig::open("cont_flush", Setup::default()).await;
        stub_group(&rig, "held", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello world"), answer(&["Hel"], 30, 3)]);
        let response = rig.call(streamed("held"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        let chunks = payloads(&frames);
        let text_at = chunks
            .iter()
            .position(|chunk| {
                chunk["choices"][0]["delta"]["content"] == "Hel"
                    && chunk["choices"][0]["delta"].get("role").is_none()
            })
            .unwrap_or_else(|| panic!("the held text is sent: {frames:?}"));
        let finish_at = chunks
            .iter()
            .position(|chunk| chunk["choices"][0]["finish_reason"] == "stop")
            .unwrap();
        assert!(text_at < finish_at, "{frames:?}");
        assert_eq!(frames.last().unwrap(), DONE);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_client_gone_before_the_continuation_opens_is_not_served() {
    bounded(async {
        let mut rig = Rig::open("cont_gone_early", Setup::default()).await;
        stub_group(&rig, "left", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        let slot: Arc<Mutex<Option<ClientStream>>> = Arc::default();
        let leaving = Arc::clone(&slot);
        rig.stub.scripts.lock().unwrap().push_back(vec![
            piece("stub-1", 1, json!({"role": "assistant", "content": ""})),
            piece("stub-1", 1, json!({"content": "Hello wor"})),
            Scripted::Pause(Duration::from_millis(300)),
            Scripted::Hook(Box::new(move || {
                drop(leaving.lock().unwrap().take());
            })),
            Scripted::Fail(overloaded()),
        ]);
        let response = rig.call(streamed("left"), &[]).await.unwrap();
        *slot.lock().unwrap() = Some(body_of(response));
        settled_operations(&rig, 1).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(rig.stub.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            rig.plans.lock().unwrap().len(),
            1,
            "nothing is admitted for a client that left"
        );
        assert_eq!(partial_items(&rig), 1);
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_client_that_leaves_while_the_continuation_opens_stops_it() {
    bounded(async {
        let mut rig = Rig::open("cont_gone_open", Setup::default()).await;
        stub_group(&rig, "leaves", continuing(|_| {}), 3, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello wor"), vec![Scripted::Stall]]);
        let response = rig.call(streamed("leaves"), &[]).await.unwrap();
        let mut body = body_of(response);
        calls_reach(&rig, 2).await;
        drop(body.next().await);
        drop(body);
        settled_operations(&rig, 2).await;
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            2,
            "no third deployment is tried for a client that left"
        );
        assert_eq!(rig.stack.in_state("dispatched").await, 0);
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_adapter_that_declares_no_prefill_is_not_a_continuation_target() {
    bounded(async {
        let mut rig = Rig::open("cont_adapter", Setup::default()).await;
        stub_group(&rig, "plain", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub.no_prefill.store(true, Ordering::SeqCst);
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello wor"), answer(&["Hello wor", "ld"], 30, 5)]);
        let response = rig.call(streamed("plain"), &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "the catalog lists the model, the adapter does not encode a prefill"
        );
        rig.close().await;
    })
    .await;
}

async fn hidden_fallback(rig: &Rig, name: &str) -> ModelGroupId {
    let spare = stub_group(
        rig,
        &format!("{name}-spare"),
        quick(|_| {}),
        1,
        PREFILL_MODEL,
    )
    .await;
    stub_group(
        rig,
        name,
        continuing(|routing| routing.fallbacks.generic = vec![spare]),
        1,
        PREFILL_MODEL,
    )
    .await
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_key_limited_to_other_groups_does_not_continue_in_the_fallback_group() {
    bounded(async {
        let setup = |models: &[&str]| Setup {
            key_models: models.iter().map(|name| (*name).to_owned()).collect(),
            ..Setup::default()
        };
        for (case, models, calls) in [
            ("cont_allowed_only", ["only"].as_slice(), 1),
            ("cont_allowed_both", ["only", "only-spare"].as_slice(), 2),
        ] {
            let mut rig = Rig::open(case, setup(models)).await;
            hidden_fallback(&rig, "only").await;
            rig.publish().await;
            rig.stub
                .scripts
                .lock()
                .unwrap()
                .extend([cut_after("Hello wor"), answer(&["Hello wor", "ld"], 30, 5)]);
            let response = rig.call(streamed("only"), &[]).await.unwrap();
            all_frames(body_of(response)).await;
            assert_eq!(rig.stub.calls.load(Ordering::SeqCst), calls, "{models:?}");
            rig.close().await;
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_pinned_deployment_is_not_left_by_a_continuation() {
    bounded(async {
        let mut rig = Rig::open("cont_pin", Setup::default()).await;
        let spare = stub_group(&rig, "pin-spare", quick(|_| {}), 1, PREFILL_MODEL).await;
        let group = rig
            .group(
                "pinned",
                ModelGroupKind::Exact,
                continuing(|routing| routing.fallbacks.generic = vec![spare]),
            )
            .await;
        let pinned = rig
            .deployment(group, STUB, closed_base(), PREFILL_MODEL)
            .await;
        rig.deployment(group, STUB, closed_base(), PREFILL_MODEL)
            .await;
        rig.publish().await;
        rig.caps.0.lock().unwrap().insert(Capability::DeploymentPin);
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello wor"), answer(&["Hello wor", "ld"], 30, 5)]);
        let mut body = streamed("pinned");
        body["litellm"] = json!({"deployment_id": pinned.to_string()});
        let response = rig.call(body, &[]).await.unwrap();
        let frames = all_frames(body_of(response)).await;
        assert!(ends_in_error(&frames), "{frames:?}");
        assert_eq!(
            rig.stub.calls.load(Ordering::SeqCst),
            1,
            "neither the group's other deployment nor the fallback group takes over"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn request_credentials_are_kept_to_deployments_that_accept_them() {
    bounded(async {
        let mut rig = Rig::open("cont_byok", Setup::default()).await;
        rig.caps.0.lock().unwrap().insert(Capability::ByokRequest);
        let open = DeploymentParams {
            clientside_credentials: Some(ClientCredentials {
                mode: ClientCredentialsMode::ApiKey,
                allowed_origins: Vec::new(),
            }),
            ..DeploymentParams::default()
        };
        for (name, spare_params, calls) in [
            ("spare-open", open.clone(), 2),
            ("spare-closed", DeploymentParams::default(), 1),
        ] {
            let spare = rig
                .group(
                    &format!("{name}-spare"),
                    ModelGroupKind::Exact,
                    quick(|_| {}),
                )
                .await;
            rig.deployment_with(spare, STUB, closed_base(), PREFILL_MODEL, &spare_params)
                .await;
            let group = rig
                .group(
                    name,
                    ModelGroupKind::Exact,
                    continuing(|routing| routing.fallbacks.generic = vec![spare]),
                )
                .await;
            rig.deployment_with(group, STUB, closed_base(), PREFILL_MODEL, &open)
                .await;
            rig.publish().await;
            let before = rig.stub.calls.load(Ordering::SeqCst);
            rig.stub
                .scripts
                .lock()
                .unwrap()
                .extend([cut_after("Hello wor"), answer(&["Hello wor", "ld"], 30, 5)]);
            let mut body = streamed(name);
            body["litellm"] = json!({"credentials": {"api_key": "caller-own-key"}});
            let response = rig.call(body, &[]).await.unwrap();
            all_frames(body_of(response)).await;
            assert_eq!(
                rig.stub.calls.load(Ordering::SeqCst) - before,
                calls,
                "{name}"
            );
            assert_eq!(rig.stack.in_state("dispatched").await, 0, "{name}");
        }
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_signature_pins_the_continuation_to_its_provider_family() {
    bounded(async {
        use litellm_app::router::provenance::wrap;
        use litellm_domain::continuity::Provenance;
        use litellm_domain::router::ContinuityDomain;
        let mut rig = Rig::open("cont_continuity", Setup::default()).await;
        let proxy = FaultProxy::start(
            format!("127.0.0.1:{}", closed_port()).parse().unwrap(),
            Fault::CaptureThenReset,
        )
        .await
        .unwrap();
        let foreign = rig
            .group("foreign", ModelGroupKind::Exact, quick(|_| {}))
            .await;
        rig.deployment(
            foreign,
            "mistral",
            base_of(proxy.addr()),
            "mistral-code-latest",
        )
        .await;
        stub_group(
            &rig,
            "own",
            continuing(|routing| routing.fallbacks.generic = vec![foreign]),
            1,
            PREFILL_MODEL,
        )
        .await;
        rig.publish().await;
        let wrapped = wrap(
            &*rig.sealer,
            &Provenance {
                domain: ContinuityDomain::ProviderFamily(STUB.to_owned()),
                team: rig.stack.fx.team,
                issued_at_ms: 1_762_000_000_000,
            },
            "raw-signature",
        );
        let with_signature = |signature: Option<&str>| {
            let mut assistant = json!({"role": "assistant", "content": "thought"});
            if let Some(signature) = signature {
                assistant["thinking_blocks"] =
                    json!([{"type": "thinking", "thinking": "x", "signature": signature}]);
            }
            json!({"model": "own", "stream": true, "messages": [
                {"role": "user", "content": "hi"}, assistant,
                {"role": "user", "content": "go on"}]})
        };
        for (signature, captured) in [(Some(wrapped.as_str()), 0), (None, 1)] {
            rig.stub
                .scripts
                .lock()
                .unwrap()
                .push_back(cut_after("Hello wor"));
            let response = rig.call(with_signature(signature), &[]).await.unwrap();
            all_frames(body_of(response)).await;
            assert_eq!(
                proxy.captured_requests().len(),
                captured,
                "signature: {signature:?}"
            );
        }
        rig.close().await;
    })
    .await;
}

fn chat_chunk(delta: Value) -> litellm_protocol::chat::Chunk {
    serde_json::from_value(json!({
        "id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": delta}],
    }))
    .unwrap()
}

fn only(set: impl FnOnce(&mut DeltaFacts)) -> DeltaFacts {
    let mut facts = DeltaFacts::default();
    set(&mut facts);
    facts
}

#[test]
fn chat_deltas_report_each_kind_of_non_text_content() {
    let rows: Vec<(Value, DeltaFacts)> = vec![
        (
            json!({"tool_calls": [{"index": 0, "id": "c", "type": "function",
                                   "function": {"name": "f", "arguments": ""}}]}),
            only(|facts| facts.tool_call = true),
        ),
        (
            json!({"function_call": {"name": "f", "arguments": ""}}),
            only(|facts| facts.tool_call = true),
        ),
        (
            json!({"reasoning_content": "thinking"}),
            only(|facts| facts.reasoning = true),
        ),
        (
            json!({"thinking_blocks": [{"type": "thinking", "thinking": "x", "signature": "s"}]}),
            only(|facts| facts.reasoning = true),
        ),
        (
            json!({"reasoning_items": [{"id": "r"}]}),
            only(|facts| facts.reasoning = true),
        ),
        (
            json!({"audio": {"data": "AAAA"}}),
            only(|facts| facts.audio = true),
        ),
        (
            json!({"images": [{"type": "image_url"}]}),
            only(|facts| facts.image = true),
        ),
        (
            json!({"annotations": [{"type": "url_citation"}]}),
            only(|facts| facts.annotation = true),
        ),
        (json!({"refusal": "no"}), only(|facts| facts.refusal = true)),
        (json!({"content": "plain text"}), DeltaFacts::default()),
        (
            json!({"role": "assistant", "content": "", "audio": null, "annotations": null,
                   "tool_calls": [], "refusal": null}),
            DeltaFacts::default(),
        ),
    ];
    for (delta, expected) in rows {
        assert_eq!(
            ChatEndpoint::delta_facts(&chat_chunk(delta.clone())),
            expected,
            "{delta}"
        );
    }
}

fn event(value: Value) -> litellm_protocol::messages::StreamEvent {
    serde_json::from_value(value).unwrap()
}

fn block_start(block: Value) -> litellm_protocol::messages::StreamEvent {
    event(json!({"type": "content_block_start", "index": 1, "content_block": block}))
}

fn block_delta(delta: Value) -> litellm_protocol::messages::StreamEvent {
    event(json!({"type": "content_block_delta", "index": 1, "delta": delta}))
}

#[test]
fn messages_events_report_each_kind_of_non_text_content() {
    let rows: Vec<(litellm_protocol::messages::StreamEvent, DeltaFacts)> = vec![
        (
            block_start(json!({"type": "tool_use", "id": "t", "name": "f", "input": {}})),
            only(|facts| facts.tool_call = true),
        ),
        (
            block_start(
                json!({"type": "server_tool_use", "id": "s", "name": "web_search", "input": {}}),
            ),
            only(|facts| facts.tool_call = true),
        ),
        (
            block_start(json!({"type": "thinking", "thinking": "", "signature": ""})),
            only(|facts| facts.reasoning = true),
        ),
        (
            block_start(json!({"type": "redacted_thinking", "data": "x"})),
            only(|facts| facts.reasoning = true),
        ),
        (
            block_start(
                json!({"type": "web_search_tool_result", "tool_use_id": "s", "content": []}),
            ),
            only(|facts| facts.other_block = true),
        ),
        (
            block_delta(json!({"type": "input_json_delta", "partial_json": "{"})),
            only(|facts| facts.tool_call = true),
        ),
        (
            block_delta(json!({"type": "thinking_delta", "thinking": "x"})),
            only(|facts| facts.reasoning = true),
        ),
        (
            block_delta(json!({"type": "signature_delta", "signature": "s"})),
            only(|facts| facts.reasoning = true),
        ),
        (
            block_delta(json!({"type": "citations_delta", "citation": {"type": "char_location"}})),
            only(|facts| facts.annotation = true),
        ),
        (
            block_delta(json!({"type": "text_delta", "text": "plain"})),
            DeltaFacts::default(),
        ),
        (
            block_start(json!({"type": "text", "text": ""})),
            DeltaFacts::default(),
        ),
    ];
    for (chunk, expected) in rows {
        assert_eq!(
            MessagesEndpoint::delta_facts(&chunk),
            expected,
            "{}",
            serde_json::to_string(&chunk).unwrap()
        );
    }
}

fn messages_request(extra: Value) -> litellm_protocol::messages::Request {
    let mut body = json!({"model": "m", "max_tokens": 64,
                          "messages": [{"role": "user", "content": "hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

#[test]
fn a_messages_request_that_shapes_its_output_cannot_be_continued() {
    for (extra, constrains) in [
        (json!({}), false),
        (json!({"tool_choice": {"type": "auto"}}), false),
        (json!({"tool_choice": {"type": "any"}}), true),
        (json!({"tool_choice": {"type": "tool", "name": "f"}}), true),
        (
            json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}),
            true,
        ),
        (json!({"thinking": {"type": "disabled"}}), false),
        (json!({"output_config": {"effort": "low"}}), true),
    ] {
        assert_eq!(
            MessagesEndpoint::constrains_output(&messages_request(extra.clone())),
            constrains,
            "{extra}"
        );
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_messages_stream_cut_after_its_stop_reason_is_not_continued() {
    bounded(async {
        let mut rig = Rig::open("cont_messages_stopped", Setup::default()).await;
        let group = rig
            .group("claude-done", ModelGroupKind::Exact, continuing(|_| {}))
            .await;
        for _ in 0..2 {
            rig.deployment(group, STUB_MESSAGES, closed_base(), MESSAGES_MODEL)
                .await;
        }
        rig.publish().await;
        rig.stub_messages.scripts.lock().unwrap().push_back(vec![
            message_start("first"),
            text_block_start(),
            messages_delta("Hello"),
            Scripted::Chunk(json!({
                "type": "message_delta", "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 5},
            })),
            super::stream::error_event(),
        ]);
        let frames = all_frames(messages_stream(&rig, "claude-done").await).await;
        let joined = frames.join("");
        assert_eq!(
            rig.stub_messages.calls.load(Ordering::SeqCst),
            1,
            "the answer was already closed, a continuation would write after its end"
        );
        assert!(joined.contains("event: error"), "{joined}");
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_continued_stream_is_one_request_with_the_tokens_and_spend_of_every_attempt() {
    bounded(async {
        let mut rig = Rig::open("cont_metrics", Setup::default()).await;
        stub_group(&rig, "stitched", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello wor"), answer(&["Hello wor", "ld"], 30, 5)]);
        let response = rig.call(streamed("stitched"), &[]).await.unwrap();
        all_frames(body_of(response)).await;
        let items = written(&rig);
        assert_eq!(items.len(), 2);
        let (first, last) = (usage_of(&items[0]), usage_of(&items[1]));
        let text = rig.metrics.render();
        let group = group_labels("stitched");
        assert_eq!(
            value_of(
                &text,
                &format!("litellm_requests_total{{{group},status_class=\"2xx\"}}")
            ),
            1.0,
            "{text}"
        );
        assert!(
            !has_series(&text, "litellm_request_failures_total{"),
            "{text}"
        );
        let input = first.prompt_total().unwrap() + last.prompt_total().unwrap();
        assert_eq!(
            value_of(
                &text,
                &tokens_series("input", "stitched", "chat", "stubchat")
            ),
            input.to_f64().unwrap(),
            "{text}"
        );
        let output =
            first.output_text + first.output_reasoning + last.output_text + last.output_reasoning;
        assert_eq!(
            value_of(
                &text,
                &tokens_series("output", "stitched", "chat", "stubchat")
            ),
            output.to_f64().unwrap(),
            "{text}"
        );
        let spend = items
            .iter()
            .map(|item| item.cost.total.amount())
            .sum::<rust_decimal::Decimal>()
            .to_f64()
            .unwrap();
        assert!(spend > 0.0);
        assert!(
            close(
                value_of(
                    &text,
                    &format!("litellm_spend_total{}", series_labels("stitched"))
                ),
                spend
            ),
            "{text}"
        );
        assert_eq!(
            value_of(
                &text,
                r#"litellm_fallbacks_total{model_group="stitched",protocol="chat",provider="none"}"#
            ),
            1.0,
            "the continuation is the one fallback: {text}"
        );
        rig.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn out_of_band_usage_sums_both_attempts() {
    bounded(async {
        let mut rig = Rig::open("cont_usage_out_of_band", Setup::default()).await;
        stub_group(&rig, "summed", continuing(|_| {}), 2, PREFILL_MODEL).await;
        rig.publish().await;
        let mut second = answer(&["Hello wor", "ld"], 30, 5);
        second.retain(|step| !matches!(step, Scripted::Chunk(chunk) if chunk["usage"].is_object()));
        rig.stub
            .scripts
            .lock()
            .unwrap()
            .extend([cut_after("Hello wor"), second]);
        let mut body = streamed("summed");
        body["stream_options"] = json!({"include_usage": true});
        let frames = all_frames(body_of(rig.call(body, &[]).await.unwrap())).await;
        let items = written(&rig);
        assert_eq!(items.len(), 2);
        let first = usage_of(&items[0]);
        let last = usage_of(&items[1]);
        let prompt = first.prompt_total().unwrap() + last.prompt_total().unwrap();
        let output = first.output_text + first.output_reasoning + last.output_text;
        let chunks = payloads(&frames);
        let usage: Vec<&Value> = chunks
            .iter()
            .map(|chunk| &chunk["usage"])
            .filter(|usage| usage.is_object())
            .collect();
        assert_eq!(usage.len(), 1, "{frames:?}");
        assert_eq!(usage[0]["prompt_tokens"], prompt);
        assert_eq!(usage[0]["completion_tokens"], output);
        rig.close().await;
    })
    .await;
}
