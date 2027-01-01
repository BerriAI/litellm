use litellm_llms::{
    anthropic::beta_headers::install_beta_headers_config,
    azure_ai::messages::transformation::AZURE_AI_MESSAGES_CONFIG,
    base_llm::{
        auth::Headers,
        messages::{
            context::{MessagesModelCapabilities, MessagesTransformContext},
            transformation::MessagesDialect,
        },
    },
    bedrock::messages::invoke::transformation::BedrockInvokeMessagesConfig,
    bedrock_mantle::messages::transformation::{
        BEDROCK_MANTLE_MESSAGES_CONFIG, BEDROCK_MANTLE_ROUTE_MESSAGES_CONFIG,
        BedrockMantleMessagesConfig,
    },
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
            "bedrock_mantle": {"resumption-2026-10-08": null},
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

fn sent(config: &impl MessagesDialect) -> (Value, Headers) {
    let context = MessagesTransformContext::new(MessagesModelCapabilities::default(), false);
    let headers = vec![(
        "anthropic-beta".to_string(),
        "resumption-2026-10-08".to_string(),
    )];
    let (request, headers) = config
        .finalize_request(resumable_request(), headers, &context)
        .unwrap();
    (
        config.wire_body(serde_json::to_value(&request).unwrap()),
        headers,
    )
}

#[rstest]
#[case::bedrock_invoke("bedrock")]
#[case::azure_ai("azure_ai")]
#[case::vertex_ai("vertex_ai")]
fn resumption_fields_drop_when_the_loaded_beta_map_stops_forwarding_the_beta(
    _loaded_map_without_resumption: (),
    #[case] host: &str,
) {
    let (body, _) = match host {
        "bedrock" => sent(&BedrockInvokeMessagesConfig),
        "azure_ai" => sent(&AZURE_AI_MESSAGES_CONFIG),
        _ => sent(&VERTEX_AI_MESSAGES_CONFIG),
    };
    assert_eq!(body.get("resumption"), None, "{body}");
    assert_eq!(body.get("server_timeout_minutes"), None, "{body}");
}

#[rstest]
#[case::bedrock_mantle(&BEDROCK_MANTLE_MESSAGES_CONFIG)]
#[case::bedrock_mantle_route(&BEDROCK_MANTLE_ROUTE_MESSAGES_CONFIG)]
fn mantle_keeps_resumption_outside_govcloud_whatever_the_loaded_beta_map_says(
    _loaded_map_without_resumption: (),
    #[case] config: &BedrockMantleMessagesConfig,
) {
    let (body, headers) = sent(config);
    assert_eq!(
        (body.get("resumption"), body.get("server_timeout_minutes")),
        (Some(&json!({"type": "enabled"})), Some(&json!(30))),
        "{body}"
    );
    assert!(
        headers.iter().any(|(name, value)| name == "anthropic-beta"
            && value
                .split(',')
                .any(|beta| beta.trim() == "resumption-2026-10-08")),
        "{headers:?}"
    );
}
