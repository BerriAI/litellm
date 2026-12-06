//! The unknown client key gate (user ruling 122): every key a protocol type keeps in `extra`, at
//! the top level or nested, is named by its dotted path, and a key the adapter does not take is
//! refused before anything is sent, or left out under `drop` when it is a top-level one.

use std::collections::BTreeSet;

use litellm_app::error::AppError;
use litellm_app::inference::extra_gate::screen;
use litellm_app::inference::{
    CallEndpoint, ChatEndpoint, CompletionsEndpoint, ImageGenerationEndpoint, MessagesEndpoint,
    ResponsesEndpoint,
};
use litellm_domain::router::policy::UnsupportedPolicy;
use serde_json::{Value, json};

use super::images::{IMAGE_MODEL, media_group, run};
use super::rig::Rig;
use crate::app::admission::e2e::Setup;
use crate::support::bounded;

fn keys<E: CallEndpoint>(body: Value) -> Vec<String> {
    let request: E::Req = serde_json::from_value(body).unwrap();
    E::unknown_keys(&request)
}

fn accepted(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|name| (*name).to_owned()).collect()
}

fn named(error: &AppError, key: &str) -> bool {
    matches!(error, AppError::InvalidRequest { reason } if reason.contains(&format!("`{key}`")))
}

#[test]
fn chat_unknown_keys_are_named_at_every_depth() {
    let found = keys::<ChatEndpoint>(json!({
        "model": "m",
        "top_k": 3,
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "hi", "x_part": 1},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA", "x_url": 1}}
            ], "cache_control": {"type": "ephemeral"}},
            {"role": "assistant", "content": "ok", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}", "x_fn": 1}}
            ]}
        ],
        "tools": [{"type": "function", "function": {"name": "f", "x_def": 1}, "x_tool": 1}],
        "tool_choice": {"type": "function", "function": {"name": "f"}, "x_choice": 1},
        "response_format": {"type": "json_schema", "json_schema": {"name": "s", "x_schema": 1}},
        "stream_options": {"include_usage": true, "x_options": 1}
    }));
    let expected = [
        "top_k",
        "messages.cache_control",
        "messages.content.x_part",
        "messages.content.image_url.x_url",
        "messages.tool_calls.function.x_fn",
        "tools.x_tool",
        "tools.function.x_def",
        "tool_choice.x_choice",
        "response_format.json_schema.x_schema",
        "stream_options.x_options",
    ];
    assert_eq!(found, expected.map(str::to_owned).to_vec());
}

#[test]
fn messages_unknown_keys_are_named_in_blocks_tools_and_configs() {
    let found = keys::<MessagesEndpoint>(json!({
        "model": "m",
        "max_tokens": 8,
        "x_top": 1,
        "messages": [{"role": "user", "x_message": 1, "content": [
            {"type": "text", "text": "hi", "citations": [], "cache_control": {"type": "ephemeral", "x_mark": 1}}
        ]}],
        "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 2}],
        "tool_choice": {"type": "auto", "x_choice": 1},
        "thinking": {"type": "enabled", "budget_tokens": 1024, "x_thinking": 1},
        "metadata": {"user_id": "u", "x_meta": 1}
    }));
    let expected = [
        "x_top",
        "metadata.x_meta",
        "messages.x_message",
        "messages.content.citations",
        "messages.content.cache_control.x_mark",
        "tools.max_uses",
        "tool_choice.x_choice",
        "thinking.x_thinking",
    ];
    assert_eq!(found, expected.map(str::to_owned).to_vec());
}

#[test]
fn responses_and_completions_unknown_keys_are_named() {
    let responses = keys::<ResponsesEndpoint>(json!({
        "model": "m",
        "x_top": 1,
        "input": [{"role": "user", "content": "hi", "x_item": 1}],
        "tools": [{"type": "web_search", "search_context_size": "low"}],
        "reasoning": {"effort": "low", "x_reasoning": 1}
    }));
    assert_eq!(
        responses,
        ["x_top", "input.x_item", "tools.search_context_size", "reasoning.x_reasoning"]
            .map(str::to_owned)
            .to_vec()
    );
    let completions = keys::<CompletionsEndpoint>(json!({
        "model": "m", "prompt": "p", "x_top": 1, "stream_options": {"x_options": 1}
    }));
    assert_eq!(
        completions,
        ["x_top", "stream_options.x_options"].map(str::to_owned).to_vec()
    );
}

#[test]
fn a_known_request_has_no_unknown_key() {
    let found = keys::<ChatEndpoint>(json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.5
    }));
    assert!(found.is_empty(), "{found:?}");
}

#[test]
fn an_unlisted_key_is_refused_under_reject_naming_it() {
    let found = vec!["seed".to_owned(), "__unknown__".to_owned()];
    let refused = screen(&found, &accepted(&["seed"]), UnsupportedPolicy::Reject).unwrap_err();
    assert!(named(&refused, "__unknown__"), "{refused:?}");
}

#[test]
fn an_unlisted_nested_key_is_refused_under_drop() {
    let found = vec!["messages.__unknown__".to_owned()];
    let refused = screen(&found, &accepted(&[]), UnsupportedPolicy::Drop).unwrap_err();
    assert!(named(&refused, "messages.__unknown__"), "{refused:?}");
}

#[test]
fn an_unlisted_top_level_key_is_dropped_under_drop() {
    let found = vec!["seed".to_owned(), "__unknown__".to_owned()];
    let dropped = screen(&found, &accepted(&["seed"]), UnsupportedPolicy::Drop).unwrap();
    assert_eq!(dropped, vec!["__unknown__".to_owned()]);
}

#[test]
fn a_listed_key_and_a_bracketed_form_key_under_a_wildcard_pass() {
    let found = vec![
        "tools.max_uses".to_owned(),
        "context[general][][key".to_owned(),
    ];
    let listed = accepted(&["tools.max_uses", "context[*"]);
    assert_eq!(screen(&found, &listed, UnsupportedPolicy::Reject).unwrap(), Vec::<String>::new());
    let other = vec!["translation[x]".to_owned()];
    assert!(screen(&other, &listed, UnsupportedPolicy::Reject).is_err());
}

#[tokio::test]
async fn an_image_request_with_an_unknown_field_is_refused_before_anything_is_sent() {
    bounded(async {
        let mut rig = Rig::open("extra_gate_image", Setup::default()).await;
        media_group(&mut rig, "img", IMAGE_MODEL, 1).await;
        let refused = run::<ImageGenerationEndpoint>(
            &rig,
            json!({ "model": "img", "prompt": "a cat", "__unknown__": 1 }),
        )
        .await
        .unwrap_err();
        assert!(named(&refused, "__unknown__"), "{refused:?}");
        assert_eq!(rig.stub_media.calls(), 0, "nothing reached the upstream");
        rig.close().await;
    })
    .await;
}
