use std::sync::atomic::{AtomicUsize, Ordering};

use litellm_llms::{
    anthropic::beta_headers::{BetaPolicy, accepted_or_unlisted, on_beta_headers_config_needed},
    azure_ai::messages::transformation::AZURE_AI_MESSAGES_CONFIG,
    base_llm::messages::{
        context::{MessagesModelCapabilities, MessagesTransformContext},
        transformation::MessagesDialect,
    },
    vertex_ai::messages::transformation::VERTEX_AI_MESSAGES_CONFIG,
};
use litellm_llms_types::formats::messages::MessagesRequest;
use litellm_llms_types::providers::anthropic::{BetaProvider, BetaSet};
use serde_json::json;

static LOAD_REQUESTS: AtomicUsize = AtomicUsize::new(0);

fn count_load_request() {
    LOAD_REQUESTS.fetch_add(1, Ordering::SeqCst);
}

fn headers(beta: Option<&str>) -> Vec<(String, String)> {
    let plain = ("content-type".to_string(), "application/json".to_string());
    match beta {
        Some(beta) => vec![plain, ("anthropic-beta".to_string(), beta.to_string())],
        None => vec![plain],
    }
}

fn plain_request() -> MessagesRequest {
    serde_json::from_value(json!({
        "model": "claude-sonnet-5-5",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        "max_tokens": 16,
    }))
    .unwrap()
}

fn finalized_without_a_beta(config: &impl MessagesDialect) {
    let context = MessagesTransformContext::new(MessagesModelCapabilities::default(), false);
    let _ = config
        .finalize_request(plain_request(), headers(None), &context)
        .unwrap();
}

#[test]
fn only_a_filter_with_a_beta_asks_for_the_unloaded_map() {
    on_beta_headers_config_needed(count_load_request);

    let unfiltered = BetaPolicy::Filter(BetaProvider::AzureAi).apply(headers(None));
    let foundry_unfiltered = accepted_or_unlisted(BetaSet::default(), BetaProvider::AzureAi);
    assert_eq!(unfiltered, headers(None));
    assert!(foundry_unfiltered.is_empty());
    finalized_without_a_beta(&AZURE_AI_MESSAGES_CONFIG);
    finalized_without_a_beta(&VERTEX_AI_MESSAGES_CONFIG);
    assert_eq!(LOAD_REQUESTS.load(Ordering::SeqCst), 0);

    let _ = BetaPolicy::Filter(BetaProvider::Bedrock).apply(headers(Some("effort-2025-11-24")));
    assert!(LOAD_REQUESTS.load(Ordering::SeqCst) >= 1);
}
