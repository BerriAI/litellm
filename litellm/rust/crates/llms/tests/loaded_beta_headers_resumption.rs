use litellm_llms::{
    anthropic::beta_headers::install_beta_headers_config,
    azure_ai::messages::transformation::AZURE_AI_MESSAGES_CONFIG,
    base_llm::messages::{
        context::{MessagesModelCapabilities, MessagesTransformContext},
        transformation::MessagesDialect,
    },
    bedrock::messages::invoke::transformation::BedrockInvokeMessagesConfig,
    vertex_ai::messages::transformation::VERTEX_AI_MESSAGES_CONFIG,
};
use litellm_llms_types::formats::messages::MessagesRequest;
use rstest::{fixture, rstest};
use serde_json::{Value, json};

#[fixture]
fn loaded_map_without_resumption() {
    install_beta_headers_config(
        serde_json::from_value(json!({
            "azure_ai": {"resumption-2026-10-08": null},
            "bedrock": {"resumption-2026-10-08": null},
            "vertex_ai": {"resumption-2026-10-08": null},
        }))
        .unwrap(),
    );
}

fn resumable_request() -> MessagesRequest {
    serde_json::from_value(json!({
        "model": "claude-sonnet-5-5",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "keep going"}]}],
        "max_tokens": 64,
        "resumption": {"type": "enabled"},
        "server_timeout_minutes": 30,
    }))
    .unwrap()
}

fn sent_body(config: &impl MessagesDialect) -> Value {
    let context = MessagesTransformContext::new(MessagesModelCapabilities::default(), false);
    let headers = vec![(
        "anthropic-beta".to_string(),
        "resumption-2026-10-08".to_string(),
    )];
    let (request, _) = config
        .finalize_request(resumable_request(), headers, &context)
        .unwrap();
    config.wire_body(serde_json::to_value(&request).unwrap())
}

#[rstest]
#[case::bedrock_invoke("bedrock")]
#[case::azure_ai("azure_ai")]
#[case::vertex_ai("vertex_ai")]
fn resumption_fields_drop_when_the_loaded_beta_map_stops_forwarding_the_beta(
    _loaded_map_without_resumption: (),
    #[case] host: &str,
) {
    let body = match host {
        "bedrock" => sent_body(&BedrockInvokeMessagesConfig),
        "azure_ai" => sent_body(&AZURE_AI_MESSAGES_CONFIG),
        _ => sent_body(&VERTEX_AI_MESSAGES_CONFIG),
    };
    assert_eq!(body.get("resumption"), None, "{body}");
    assert_eq!(body.get("server_timeout_minutes"), None, "{body}");
}
