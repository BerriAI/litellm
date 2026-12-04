//! What step 0 reads of a request and what a tier may change in it (design §8.24.1): the
//! conversation of each text endpoint, and the whitelisted overrides in each endpoint's own
//! field names. Connection fields cannot be expressed in a tier at all (the profile parser
//! refuses them, `domain::smart_routing_profile`), so no case here could put one in a body.

use litellm_app::router::smart::params::{messages_of, overlay};
use litellm_domain::smart_routing::text::{Content, ContentPart, Role, last_user_text};
use litellm_domain::smart_routing::tiers::{ReasoningEffort, Thinking, ThinkingKind, TierParams};
use litellm_ports::provider::Protocol;
use serde_json::json;

#[test]
fn a_chat_conversation_keeps_roles_and_only_the_text_of_list_content() {
    let body = json!({"model": "auto", "messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [
            {"type": "text", "text": "first"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            {"type": "text", "text": "second"}]},
    ]});

    let messages = messages_of(&body);

    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, Role::Other);
    assert_eq!(
        messages[1].content,
        Some(Content::Parts(vec![
            ContentPart::Text("first".to_owned()),
            ContentPart::Other,
            ContentPart::Text("second".to_owned()),
        ]))
    );
    assert_eq!(
        last_user_text(&messages, 2000).as_deref(),
        Some("first second")
    );
}

#[test]
fn a_responses_string_input_is_one_user_message() {
    let messages = messages_of(&json!({"model": "auto", "input": "hello there"}));

    assert_eq!(last_user_text(&messages, 5).as_deref(), Some("hello"));
}

#[test]
fn a_responses_item_list_reads_input_text_and_skips_items_without_a_role() {
    let body = json!({"model": "auto", "input": [
        {"type": "function_call_output", "call_id": "c1", "output": "42"},
        {"role": "user", "content": [{"type": "input_text", "text": "what is 6 x 7"}]},
    ]});

    let messages = messages_of(&body);

    assert_eq!(messages[0].role, Role::Other);
    assert_eq!(messages[0].content, None);
    assert_eq!(
        last_user_text(&messages, 2000).as_deref(),
        Some("what is 6 x 7")
    );
}

#[test]
fn a_body_without_a_conversation_has_no_messages() {
    assert!(messages_of(&json!({"model": "auto"})).is_empty());
}

fn tier() -> TierParams {
    TierParams {
        reasoning_effort: Some(ReasoningEffort::High),
        max_tokens: Some(512),
        temperature: Some(0.25),
        thinking: Some(Thinking {
            kind: ThinkingKind::Enabled,
            budget_tokens: Some(2048),
        }),
    }
}

#[test]
fn a_tier_overrides_the_chat_parameters_it_names_and_leaves_the_rest() {
    let mut body = json!({"model": "auto", "max_tokens": 9000, "top_p": 0.5, "messages": []});

    overlay(&mut body, &tier(), Protocol::Chat);

    assert_eq!(body["max_tokens"], 512);
    assert_eq!(body["temperature"], 0.25);
    assert_eq!(body["reasoning_effort"], "high");
    assert_eq!(body["thinking"]["type"], "enabled");
    assert_eq!(body["thinking"]["budget_tokens"], 2048);
    assert_eq!(body["top_p"], 0.5);
}

#[test]
fn a_tier_writes_responses_parameters_under_the_responses_field_names() {
    let mut body = json!({"model": "auto", "input": "hi", "reasoning": {"summary": "auto"}});

    overlay(&mut body, &tier(), Protocol::Responses);

    assert_eq!(body["max_output_tokens"], 512);
    assert_eq!(body["reasoning"]["effort"], "high");
    assert_eq!(body["reasoning"]["summary"], "auto");
    assert!(body.get("max_tokens").is_none());
    assert!(body.get("thinking").is_none(), "{body}");
}

#[test]
fn a_tier_leaves_out_what_the_messages_endpoint_has_no_field_for() {
    let mut body = json!({"model": "auto", "max_tokens": 100, "messages": []});

    overlay(&mut body, &tier(), Protocol::Messages);

    assert_eq!(body["max_tokens"], 512);
    assert_eq!(body["thinking"]["type"], "enabled");
    assert!(body.get("reasoning_effort").is_none(), "{body}");
}

#[test]
fn an_empty_tier_changes_nothing() {
    let mut body = json!({"model": "auto", "max_tokens": 9000});
    let before = body.clone();

    overlay(&mut body, &TierParams::default(), Protocol::Chat);

    assert_eq!(body, before);
}
