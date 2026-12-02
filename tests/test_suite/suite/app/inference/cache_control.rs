//! The group's prompt-cache breakpoints on the request an attempt sends: the chat and messages
//! endpoints place them through their own wire shapes (a message with raw-JSON content, a system
//! prompt kept as raw JSON) and re-encode the request only when one was placed.

use litellm_app::inference::{CallEndpoint, ChatEndpoint, MessagesEndpoint};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::cache::{BreakpointDialect, CachePolicy};
use litellm_protocol::{chat, messages};
use litellm_test_suite::tenant::GroupPolicy;
use serde_json::{Value, json};
use url::Url;

use super::rig::{
    ANTHROPIC_STUB, OPENAI_STUB, Rig, STUB, STUB_MESSAGES, Scripted, StubChat, closed_base,
};
use super::stream::{all_frames, messages_stream};
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

fn policy(points: Value) -> CachePolicy {
    serde_json::from_value(json!({ "cache_control_injection_points": points })).unwrap()
}

fn chat_request(body: Value) -> chat::Request {
    serde_json::from_value(body).unwrap()
}

fn messages_request(body: Value) -> messages::Request {
    serde_json::from_value(body).unwrap()
}

fn wire<T: serde::Serialize>(request: &T) -> Value {
    serde_json::to_value(request).unwrap()
}

#[test]
fn chat_request_gets_its_breakpoints_as_content_blocks_and_tool_marks_reserve_slots() {
    let mut request = chat_request(json!({
        "model": "claude",
        "messages": [
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "q1"},
            {"role": "user", "content": "q2"},
        ],
        "tools": [{"type": "function", "function": {"name": "f"}, "cache_control": {"type": "ephemeral"}}],
    }));
    let added = <ChatEndpoint as CallEndpoint>::inject_cache_control(
        &mut request,
        &policy(json!([{"location": "message", "role": "system"}, {"location": "message", "role": "user"}])),
        BreakpointDialect::Anthropic,
    )
    .unwrap();
    assert_eq!(
        added, 3,
        "four slots, one reserved by the client's tool mark"
    );
    let body = wire(&request);
    let mark = json!({"type": "ephemeral"});
    assert_eq!(
        body["messages"],
        json!([
            {"role": "system", "content": [{"type": "text", "text": "rules", "cache_control": mark}]},
            {"role": "user", "content": [{"type": "text", "text": "q1", "cache_control": mark}]},
            {"role": "user", "content": [{"type": "text", "text": "q2", "cache_control": mark}]},
        ])
    );
    assert!(body.get("prompt_cache_options").is_none());
}

#[test]
fn chat_request_is_left_byte_identical_when_nothing_is_placed() {
    let body = json!({"model": "claude", "messages": [{"role": "user", "content": "q"}]});
    let mut request = chat_request(body.clone());
    let added = <ChatEndpoint as CallEndpoint>::inject_cache_control(
        &mut request,
        &CachePolicy::default(),
        BreakpointDialect::Anthropic,
    )
    .unwrap();
    assert_eq!(added, 0);
    assert_eq!(wire(&request), body);
}

#[test]
fn openai_dialect_marks_the_part_and_asks_for_implicit_caching_unless_the_client_chose() {
    let points = policy(json!([{"location": "message", "index": -1}]));
    let mut request = chat_request(json!({
        "model": "gpt-5.6",
        "messages": [{"role": "user", "content": "q"}],
    }));
    let added = <ChatEndpoint as CallEndpoint>::inject_cache_control(
        &mut request,
        &points,
        BreakpointDialect::OpenAi,
    )
    .unwrap();
    assert_eq!(added, 1);
    let body = wire(&request);
    assert_eq!(
        body["messages"][0]["content"],
        json!([{"type": "text", "text": "q", "prompt_cache_breakpoint": {"mode": "explicit"}}])
    );
    assert_eq!(body["prompt_cache_options"], json!({"mode": "implicit"}));

    let mut chosen = chat_request(json!({
        "model": "gpt-5.6",
        "messages": [{"role": "user", "content": "q"}],
        "prompt_cache_options": {"mode": "explicit"},
    }));
    <ChatEndpoint as CallEndpoint>::inject_cache_control(
        &mut chosen,
        &points,
        BreakpointDialect::OpenAi,
    )
    .unwrap();
    assert_eq!(
        wire(&chosen)["prompt_cache_options"],
        json!({"mode": "explicit"})
    );
}

#[test]
fn messages_request_marks_its_system_prompt_first_and_counts_the_top_level_mark() {
    let mut request = messages_request(json!({
        "model": "claude",
        "max_tokens": 10,
        "system": "rules",
        "cache_control": {"type": "ephemeral"},
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "user", "content": [{"type": "text", "text": "q2"}]},
            {"role": "user", "content": "q3"},
            {"role": "user", "content": "q4"},
        ],
    }));
    let added = <MessagesEndpoint as CallEndpoint>::inject_cache_control(
        &mut request,
        &policy(json!([{"location": "message", "role": "system"}, {"location": "message", "role": "user"}])),
        BreakpointDialect::Anthropic,
    )
    .unwrap();
    assert_eq!(
        added, 3,
        "the top-level cache_control holds one of the four slots"
    );
    let body = wire(&request);
    let mark = json!({"type": "ephemeral"});
    assert_eq!(
        body["system"],
        json!([{"type": "text", "text": "rules", "cache_control": mark}])
    );
    assert_eq!(
        body["messages"][0]["content"],
        json!([{"type": "text", "text": "q1", "cache_control": mark}])
    );
    assert_eq!(body["messages"][1]["content"][0]["cache_control"], mark);
    assert_eq!(body["messages"][2]["content"], json!("q3"));
}

#[test]
fn messages_request_takes_only_the_anthropic_dialect() {
    let body = json!({
        "model": "gpt-5.6",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "q"}],
    });
    let mut request = messages_request(body.clone());
    let added = <MessagesEndpoint as CallEndpoint>::inject_cache_control(
        &mut request,
        &policy(json!([{"location": "message", "index": -1}])),
        BreakpointDialect::OpenAi,
    )
    .unwrap();
    assert_eq!(added, 0);
    assert_eq!(wire(&request), body);
}

const CLAUDE: &str = "claude-sonnet-4-5";
const GPT: &str = "gpt-5.6";

fn marking_group(points: bool) -> GroupPolicy {
    GroupPolicy {
        cache: if points {
            policy(json!([{"location": "message", "index": -1}]))
        } else {
            CachePolicy::default()
        },
        ..GroupPolicy::default()
    }
}

/// One call to a group whose single deployment is served by `provider` at `base`; the messages
/// the stub of that provider received.
async fn sent_messages(
    name: &str,
    provider: &str,
    base: Url,
    model: &str,
    points: bool,
    stub_of: impl FnOnce(&Rig) -> &std::sync::Arc<StubChat>,
) -> Vec<Value> {
    let mut rig = Rig::open(name, Setup::default()).await;
    let group = rig
        .group("marked", ModelGroupKind::Exact, marking_group(points))
        .await;
    rig.deployment(group, provider, base, model).await;
    rig.publish().await;
    rig.call(
        json!({"model": "marked", "max_tokens": 5,
               "messages": [{"role": "user", "content": "hi"}]}),
        &[],
    )
    .await
    .unwrap();
    let seen = stub_of(&rig).seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1, "one call reached the provider");
    let messages = wire(&seen[0])["messages"].as_array().unwrap().clone();
    rig.close().await;
    messages
}

fn is_marked(messages: &[Value]) -> bool {
    let text = Value::Array(messages.to_vec()).to_string();
    text.contains("cache_control") || text.contains("prompt_cache_breakpoint")
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_attempt_served_by_anthropic_carries_the_groups_cache_control() {
    bounded(async {
        let sent = sent_messages(
            "cc_anthropic",
            ANTHROPIC_STUB,
            closed_base(),
            CLAUDE,
            true,
            |r| &r.stub_anthropic,
        )
        .await;
        assert_eq!(
            sent[0]["content"],
            json!([{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}])
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_attempt_served_by_openai_itself_carries_the_breakpoint_dialect() {
    bounded(async {
        let base = Url::parse("https://api.openai.com/v1").unwrap();
        let sent = sent_messages("cc_openai", OPENAI_STUB, base, GPT, true, |r| {
            &r.stub_openai
        })
        .await;
        assert_eq!(
            sent[0]["content"],
            json!([{"type": "text", "text": "hi", "prompt_cache_breakpoint": {"mode": "explicit"}}])
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_attempt_served_by_another_provider_id_is_left_unmarked() {
    bounded(async {
        let sent = sent_messages("cc_other", STUB, closed_base(), CLAUDE, true, |r| &r.stub).await;
        assert!(!is_marked(&sent), "{sent:?}");
        assert_eq!(sent[0]["content"], json!("hi"));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_openai_compatible_deployment_on_another_host_is_left_unmarked() {
    bounded(async {
        let base = Url::parse("https://openai-compatible.example.test/v1").unwrap();
        let sent = sent_messages("cc_compat", OPENAI_STUB, base, GPT, true, |r| {
            &r.stub_openai
        })
        .await;
        assert!(!is_marked(&sent), "{sent:?}");
        let lookalike = Url::parse("https://api.openai.com.example.test/v1").unwrap();
        let sent = sent_messages("cc_lookalike", OPENAI_STUB, lookalike, GPT, true, |r| {
            &r.stub_openai
        })
        .await;
        assert!(!is_marked(&sent), "{sent:?}");
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_group_with_no_injection_policy_is_left_unmarked_on_both_providers() {
    bounded(async {
        let sent = sent_messages(
            "cc_none_a",
            ANTHROPIC_STUB,
            closed_base(),
            CLAUDE,
            false,
            |r| &r.stub_anthropic,
        )
        .await;
        assert!(!is_marked(&sent), "{sent:?}");
        let base = Url::parse("https://api.openai.com/v1").unwrap();
        let sent = sent_messages("cc_none_o", OPENAI_STUB, base, GPT, false, |r| {
            &r.stub_openai
        })
        .await;
        assert!(!is_marked(&sent), "{sent:?}");
    })
    .await;
}

/// One /v1/messages call to a group served by `provider`; the chat messages the chat-only stub
/// received (the request is marked first, then bridged to chat).
async fn sent_for_messages_call(
    name: &str,
    provider: &str,
    stub_of: impl FnOnce(&Rig) -> &std::sync::Arc<StubChat>,
) -> Vec<Value> {
    let mut rig = Rig::open(name, Setup::default()).await;
    let group = rig
        .group("marked", ModelGroupKind::Exact, marking_group(true))
        .await;
    rig.deployment(group, provider, closed_base(), CLAUDE).await;
    rig.publish().await;
    rig.pipeline::<MessagesEndpoint>()
        .run(rig.inbound(
            json!({"model": "marked", "max_tokens": 5,
                   "messages": [{"role": "user", "content": "hi"}]}),
            &[],
        ))
        .await
        .unwrap();
    let seen = stub_of(&rig).seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1, "one call reached the provider");
    let messages = wire(&seen[0])["messages"].as_array().unwrap().clone();
    rig.close().await;
    messages
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_messages_request_served_by_anthropic_carries_the_groups_cache_control() {
    bounded(async {
        let sent =
            sent_for_messages_call("cc_msg_anthropic", ANTHROPIC_STUB, |r| &r.stub_anthropic).await;
        assert_eq!(
            sent[0]["content"],
            json!([{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}])
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_same_messages_request_through_another_provider_id_stays_unmarked() {
    bounded(async {
        let sent = sent_for_messages_call("cc_msg_other", STUB, |r| &r.stub).await;
        assert!(!is_marked(&sent), "{sent:?}");
    })
    .await;
}

/// The events of a complete messages stream, so the call settles and the stub's request is the
/// one under test.
fn complete_messages_script() -> Vec<Scripted> {
    vec![
        Scripted::Chunk(json!({
            "type": "message_start",
            "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude",
                        "content": [], "stop_reason": null,
                        "usage": {"input_tokens": 25, "output_tokens": 1}},
        })),
        Scripted::Chunk(json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "text", "text": ""},
        })),
        Scripted::Chunk(json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": "ok"},
        })),
        Scripted::Chunk(json!({"type": "content_block_stop", "index": 0})),
        Scripted::Chunk(json!({
            "type": "message_delta", "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 2},
        })),
        Scripted::Chunk(json!({"type": "message_stop"})),
    ]
}

/// One streaming /v1/messages call to a group served natively by a messages-speaking stub; the
/// messages that stub received, as the wire carries them.
async fn sent_to_native_messages_stub(name: &str, native_anthropic: bool) -> Vec<Value> {
    let mut rig = if native_anthropic {
        Rig::open_messages_native_anthropic(name, Setup::default()).await
    } else {
        Rig::open(name, Setup::default()).await
    };
    let group = rig
        .group("marked", ModelGroupKind::Exact, marking_group(true))
        .await;
    let provider = if native_anthropic {
        ANTHROPIC_STUB
    } else {
        STUB_MESSAGES
    };
    rig.deployment(group, provider, closed_base(), CLAUDE).await;
    rig.publish().await;
    let stub = if native_anthropic {
        &rig.stub_messages_anthropic
    } else {
        &rig.stub_messages
    };
    stub.scripts
        .lock()
        .unwrap()
        .push_back(complete_messages_script());
    let frames = all_frames(messages_stream(&rig, "marked").await).await;
    assert!(!frames.join("").contains("event: error"), "{frames:?}");
    let seen = stub.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1, "one call reached the messages stub");
    let messages = wire(&seen[0])["messages"].as_array().unwrap().clone();
    rig.close().await;
    messages
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_messages_native_anthropic_deployment_receives_the_groups_cache_control() {
    bounded(async {
        let sent = sent_to_native_messages_stub("cc_msg_native_anthropic", true).await;
        assert_eq!(
            sent[0]["content"],
            json!([{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}])
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_messages_native_deployment_under_another_provider_id_is_left_unmarked() {
    bounded(async {
        let sent = sent_to_native_messages_stub("cc_msg_native_other", false).await;
        assert!(!is_marked(&sent), "{sent:?}");
        assert_eq!(sent[0]["content"], json!("hi"));
    })
    .await;
}
