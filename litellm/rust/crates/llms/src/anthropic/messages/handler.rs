use litellm_llms_types::{
    formats::messages::{
        AdaptiveThinking, EnabledThinking, Message, MessagesOptionalParams, MessagesRequest,
        ThinkingConfig, ThinkingDisplay,
    },
    recognized::Recognized,
};
use serde_json::{Value, json};

use crate::{
    Error, ErrorDetail,
    anthropic::common_utils::{
        drop_non_string_system_texts, drop_non_string_user_texts, drop_raw_non_string_user_texts,
        fill_empty_raw_tool_use_ids, fill_empty_tool_use_ids,
        flatten_unencrypted_raw_web_search_results, flatten_unencrypted_web_search_results,
        map_messages, map_messages_rejecting_emptied, non_string_system_text_path,
        non_string_user_text_path, replay_gateway_calls, sanitize_raw_tool_use_ids,
        sanitize_tool_use_ids, strip_empty_content_blocks, strip_empty_raw_content_blocks,
        strip_provider_specific_fields, strip_raw_provider_specific_fields,
    },
    base_llm::messages::context::MessagesShapeOptions,
};

pub fn shape_anthropic_messages_request(
    request: MessagesRequest,
    options: MessagesShapeOptions,
) -> Result<MessagesRequest, Error> {
    shape_messages_request(request, options, true)
}

pub fn shape_anthropic_messages_request_keeping_tool_use_ids(
    request: MessagesRequest,
    options: MessagesShapeOptions,
) -> Result<MessagesRequest, Error> {
    shape_messages_request(request, options, false)
}

pub fn with_sanitized_tool_use_ids(request: MessagesRequest) -> MessagesRequest {
    MessagesRequest {
        messages: map_messages(
            request.messages,
            sanitize_tool_use_ids,
            sanitize_raw_tool_use_ids,
        ),
        ..request
    }
}

fn shape_messages_request(
    request: MessagesRequest,
    options: MessagesShapeOptions,
    rewrites_tool_use_ids: bool,
) -> Result<MessagesRequest, Error> {
    if !options.drops_unsupported_params
        && let Some(path) = non_string_user_text_path(&request.messages)
            .or_else(|| non_string_system_text_path(request.params.system.as_ref()))
    {
        return Err(Error::InvalidRequest(ErrorDetail::NonStringText { path }));
    }
    let messages = if options.presanitized {
        map_messages(
            request.messages,
            strip_provider_specific_fields,
            strip_raw_provider_specific_fields,
        )
    } else {
        map_messages(
            request.messages,
            |messages| sanitize_anthropic_messages(messages, rewrites_tool_use_ids),
            |message| sanitize_raw_anthropic_message(message, rewrites_tool_use_ids),
        )
    };
    let shaped = MessagesRequest {
        messages,
        params: MessagesOptionalParams {
            metadata: request
                .params
                .metadata
                .as_ref()
                .map(validate_anthropic_api_metadata)
                .transpose()?,
            thinking: with_reasoning_auto_summary(
                request.params.thinking,
                options.reasoning_auto_summary,
            ),
            ..request.params
        },
        ..request
    };
    if options.drops_unsupported_params && !options.presanitized {
        without_non_string_texts(shaped)
    } else {
        Ok(shaped)
    }
}

pub(super) fn without_non_string_texts(request: MessagesRequest) -> Result<MessagesRequest, Error> {
    Ok(MessagesRequest {
        messages: map_messages_rejecting_emptied(
            request.messages,
            drop_non_string_user_texts,
            drop_raw_non_string_user_texts,
        )?,
        params: MessagesOptionalParams {
            system: request.params.system.and_then(drop_non_string_system_texts),
            ..request.params
        },
        ..request
    })
}

fn sanitize_anthropic_messages(
    messages: Vec<Message>,
    rewrites_tool_use_ids: bool,
) -> Vec<Message> {
    let stripped = strip_empty_content_blocks(replay_gateway_calls(messages));
    let identified = if rewrites_tool_use_ids {
        sanitize_tool_use_ids(stripped)
    } else {
        fill_empty_tool_use_ids(stripped)
    };
    strip_provider_specific_fields(flatten_unencrypted_web_search_results(identified))
}

fn sanitize_raw_anthropic_message(message: Value, rewrites_tool_use_ids: bool) -> Option<Value> {
    strip_empty_raw_content_blocks(message)
        .and_then(|stripped| {
            if rewrites_tool_use_ids {
                sanitize_raw_tool_use_ids(stripped)
            } else {
                fill_empty_raw_tool_use_ids(stripped)
            }
        })
        .and_then(flatten_unencrypted_raw_web_search_results)
        .and_then(strip_raw_provider_specific_fields)
}

fn validate_anthropic_api_metadata(metadata: &Value) -> Result<Value, Error> {
    let Value::Object(fields) = metadata else {
        return Err(Error::InvalidRequest(crate::ErrorDetail::InvalidValue {
            field: "metadata",
            expected: "an object",
            actual: metadata.clone(),
        }));
    };
    match fields.get("user_id") {
        None | Some(Value::Null) => Ok(json!({})),
        Some(Value::String(user_id)) => Ok(json!({"user_id": user_id})),
        Some(other) => Err(Error::InvalidRequest(crate::ErrorDetail::InvalidValue {
            field: "metadata.user_id",
            expected: "a string",
            actual: other.clone(),
        })),
    }
}

fn with_reasoning_auto_summary(
    thinking: Option<Recognized<ThinkingConfig>>,
    enabled: bool,
) -> Option<Recognized<ThinkingConfig>> {
    if !enabled {
        return thinking;
    }
    let summarized = Some(Recognized::Known(ThinkingDisplay::Summarized));
    match thinking {
        Some(Recognized::Known(ThinkingConfig::Enabled(enabled))) => Some(Recognized::Known(
            ThinkingConfig::Enabled(EnabledThinking {
                display: summarized,
                ..enabled
            }),
        )),
        Some(Recognized::Known(ThinkingConfig::Adaptive(adaptive))) => Some(Recognized::Known(
            ThinkingConfig::Adaptive(AdaptiveThinking {
                display: summarized,
                ..adaptive
            }),
        )),
        Some(Recognized::Unrecognized(Value::Object(fields))) => {
            Some(Recognized::Unrecognized(Value::Object(
                fields
                    .into_iter()
                    .filter(|(key, _)| key != "display")
                    .chain([("display".to_string(), json!("summarized"))])
                    .collect(),
            )))
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn messages(value: Value) -> Vec<Message> {
        serde_json::from_value(value).unwrap()
    }

    fn request(body: Value) -> MessagesRequest {
        serde_json::from_value(body).unwrap()
    }

    #[rstest]
    #[case::empty_text_next_to_a_tool_use(
        json!([{"role": "assistant", "content": [
            {"type": "text", "text": "   "},
            {"type": "tool_use", "id": "t", "name": "B", "input": {}}
        ]}]),
        json!([{"role": "assistant", "content": [
            {"type": "tool_use", "id": "t", "name": "B", "input": {}}
        ]}]),
    )]
    #[case::cross_provider_tool_ids(
        json!([
            {"role": "assistant", "content": [{"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "ok"}]}
        ]),
        json!([
            {"role": "assistant", "content": [{"type": "tool_use", "id": "functions_Bash_0", "name": "Bash", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "functions_Bash_0", "content": "ok"}]}
        ]),
    )]
    #[case::replayed_unencrypted_web_search_results(
        json!([
            {"role": "user", "content": "latest litellm version?"},
            {"role": "assistant", "content": [
                {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "latest litellm version"}},
                {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [{
                    "type": "web_search_result",
                    "url": "https://github.com/BerriAI/litellm/releases",
                    "title": "Releases",
                    "page_age": null,
                    "encrypted_content": "",
                    "snippet": "Latest release v1.95.0"
                }]}
            ]},
            {"role": "user", "content": "which version?"}
        ]),
        json!([
            {"role": "user", "content": "latest litellm version?"},
            {"role": "assistant", "content": [{
                "type": "text",
                "text": "Web search results for 'latest litellm version':\n\nTitle: Releases\nURL: https://github.com/BerriAI/litellm/releases\nSnippet: Latest release v1.95.0"
            }]},
            {"role": "user", "content": "which version?"}
        ]),
    )]
    #[case::replayed_provider_specific_fields(
        json!([
            {"role": "assistant", "content": [{
                "type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Paris"},
                "provider_specific_fields": {"signature": "sig_abc"}
            }]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "Sunny"}]}
        ]),
        json!([
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Paris"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "Sunny"}]}
        ]),
    )]
    #[case::ids_are_normalized_before_web_search_results_flatten(
        json!([
            {"role": "user", "content": "run it"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": ""},
                {"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {}, "provider_specific_fields": {"x": 1}},
                {"type": "server_tool_use", "id": "srv.1", "name": "web_search", "input": {"query": "q"}, "provider_specific_fields": {"x": 2}},
                {"type": "web_search_tool_result", "tool_use_id": "srv.1", "provider_specific_fields": {"x": 3}, "content": [
                    {"type": "web_search_result", "url": "u", "title": "", "encrypted_content": "", "provider_specific_fields": {"x": 4}}
                ]}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "ok"}]},
            {"role": "assistant", "content": [{"type": "text", "text": " "}]}
        ]),
        json!([
            {"role": "user", "content": "run it"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "tool_use", "id": "functions_Bash_0", "name": "Bash", "input": {}},
                {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "q"}},
                {"type": "text", "text": "Web search results:\n\nURL: u"}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "functions_Bash_0", "content": "ok"}]}
        ]),
    )]
    #[case::mcp_gateway_call_made_beside_a_client_call(
        json!([
            {"role": "user", "content": "add 2 and 3, and read /etc/hostname"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Adding and reading."},
                {"type": "mcp_tool_use", "id": "litellm_mcp_0_toolu_add", "name": "add", "server_name": "math", "input": {"a": 2, "b": 3}},
                {"type": "mcp_tool_result", "tool_use_id": "litellm_mcp_0_toolu_add", "is_error": false, "content": [{"type": "text", "text": "5"}]},
                {"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {"file_path": "/etc/hostname"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_read", "content": "laptop"}]}
        ]),
        json!([
            {"role": "user", "content": "add 2 and 3, and read /etc/hostname"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Adding and reading."},
                {"type": "tool_use", "id": "toolu_add", "name": "add", "input": {"a": 2, "b": 3}},
                {"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {"file_path": "/etc/hostname"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_add", "content": [{"type": "text", "text": "5"}], "is_error": false},
                {"type": "tool_result", "tool_use_id": "toolu_read", "content": "laptop"}
            ]}
        ]),
    )]
    #[case::mcp_gateway_calls_from_earlier_rounds(
        json!([
            {"role": "user", "content": "add 2 and 3 and 4 and 5, add 1 and 1, then read /etc/hostname"},
            {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "litellm_mcp_2_toolu_add", "name": "add", "server_name": "math", "input": {"a": 2, "b": 3}},
                {"type": "mcp_tool_result", "tool_use_id": "litellm_mcp_2_toolu_add", "is_error": false, "content": [{"type": "text", "text": "5"}]},
                {"type": "mcp_tool_use", "id": "litellm_mcp_2_toolu_add_more", "name": "add", "server_name": "math", "input": {"a": 4, "b": 5}},
                {"type": "mcp_tool_result", "tool_use_id": "litellm_mcp_2_toolu_add_more", "is_error": false, "content": [{"type": "text", "text": "9"}]},
                {"type": "mcp_tool_use", "id": "litellm_mcp_1_toolu_add_ones", "name": "add", "server_name": "math", "input": {"a": 1, "b": 1}},
                {"type": "mcp_tool_result", "tool_use_id": "litellm_mcp_1_toolu_add_ones", "is_error": false, "content": [{"type": "text", "text": "2"}]},
                {"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {"file_path": "/etc/hostname"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_read", "content": "laptop"}]}
        ]),
        json!([
            {"role": "user", "content": "add 2 and 3 and 4 and 5, add 1 and 1, then read /etc/hostname"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_add", "name": "add", "input": {"a": 2, "b": 3}},
                {"type": "tool_use", "id": "toolu_add_more", "name": "add", "input": {"a": 4, "b": 5}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_add", "content": [{"type": "text", "text": "5"}], "is_error": false},
                {"type": "tool_result", "tool_use_id": "toolu_add_more", "content": [{"type": "text", "text": "9"}], "is_error": false}
            ]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_add_ones", "name": "add", "input": {"a": 1, "b": 1}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_add_ones", "content": [{"type": "text", "text": "2"}], "is_error": false}
            ]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {"file_path": "/etc/hostname"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_read", "content": "laptop"}]}
        ]),
    )]
    #[case::mcp_gateway_call_with_the_clients_cache_breakpoints(
        json!([
            {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "litellm_mcp_0_toolu_add", "name": "add", "server_name": "math", "input": {"a": 2, "b": 3}, "cache_control": {"type": "ephemeral"}},
                {"type": "mcp_tool_result", "tool_use_id": "litellm_mcp_0_toolu_add", "is_error": false, "content": [{"type": "text", "text": "5"}], "cache_control": {"type": "ephemeral"}},
                {"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_read", "content": "laptop"}]}
        ]),
        json!([
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_add", "name": "add", "input": {"a": 2, "b": 3}, "cache_control": {"type": "ephemeral"}},
                {"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_add", "content": [{"type": "text", "text": "5"}], "is_error": false, "cache_control": {"type": "ephemeral"}},
                {"type": "tool_result", "tool_use_id": "toolu_read", "content": "laptop"}
            ]}
        ]),
    )]
    #[case::mcp_gateway_call_that_lost_its_result(
        json!([
            {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "litellm_mcp_0_toolu_add", "name": "add", "server_name": "math", "input": {}},
                {"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_read", "content": "laptop"}]}
        ]),
        json!([
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_read", "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_read", "content": "laptop"}]}
        ]),
    )]
    #[case::mcp_blocks_from_anthropics_own_connector(
        json!([
            {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "mcptoolu_01", "name": "add", "server_name": "math", "input": {}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_01", "is_error": false, "content": [{"type": "text", "text": "5"}]}
            ]}
        ]),
        json!([
            {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "mcptoolu_01", "name": "add", "server_name": "math", "input": {}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_01", "is_error": false, "content": [{"type": "text", "text": "5"}]}
            ]}
        ]),
    )]
    fn sanitize_anthropic_messages_cleans_replayed_history(
        #[case] history: Value,
        #[case] expected: Value,
    ) {
        assert_eq!(
            serde_json::to_value(sanitize_anthropic_messages(messages(history), true)).unwrap(),
            expected
        );
    }

    #[rstest]
    #[case::keeps_only_user_id(json!({"user_id": "u-1", "trace_id": "internal"}), Ok(json!({"user_id": "u-1"})))]
    #[case::null_user_id(json!({"user_id": null, "trace_id": "internal"}), Ok(json!({})))]
    #[case::no_user_id(json!({"trace_id": "internal"}), Ok(json!({})))]
    #[case::empty(json!({}), Ok(json!({})))]
    #[case::numeric_user_id(
        json!({"user_id": 123}),
        Err(invalid_value("metadata.user_id", "a string", json!(123))),
    )]
    #[case::boolean_user_id(
        json!({"user_id": true}),
        Err(invalid_value("metadata.user_id", "a string", json!(true))),
    )]
    #[case::not_an_object(
        json!(["u-1"]),
        Err(invalid_value("metadata", "an object", json!(["u-1"]))),
    )]
    fn validate_anthropic_api_metadata_passes_only_a_string_user_id(
        #[case] metadata: Value,
        #[case] expected: Result<Value, Error>,
    ) {
        assert_eq!(validate_anthropic_api_metadata(&metadata), expected);
    }

    fn invalid_value(field: &'static str, expected: &'static str, actual: Value) -> Error {
        Error::InvalidRequest(crate::ErrorDetail::InvalidValue {
            field,
            expected,
            actual,
        })
    }

    #[rstest]
    #[case::adaptive(
        Some(json!({"type": "adaptive", "budget_tokens": 5000})),
        true,
        Some(json!({"type": "adaptive", "budget_tokens": 5000, "display": "summarized"})),
    )]
    #[case::enabled(
        Some(json!({"type": "enabled", "budget_tokens": 10000})),
        true,
        Some(json!({"type": "enabled", "budget_tokens": 10000, "display": "summarized"})),
    )]
    #[case::no_type(Some(json!({})), true, Some(json!({"display": "summarized"})))]
    #[case::display_omitted_is_overridden(
        Some(json!({"type": "enabled", "budget_tokens": 10000, "display": "omitted"})),
        true,
        Some(json!({"type": "enabled", "budget_tokens": 10000, "display": "summarized"})),
    )]
    #[case::display_summarized_is_kept(
        Some(json!({"type": "enabled", "display": "summarized"})),
        true,
        Some(json!({"type": "enabled", "display": "summarized"})),
    )]
    #[case::disabled_thinking(Some(json!({"type": "disabled"})), true, Some(json!({"type": "disabled"})))]
    #[case::between_tools_thinking(
        Some(json!({"type": "between_tools"})),
        true,
        Some(json!({"type": "between_tools"})),
    )]
    #[case::flag_off(
        Some(json!({"type": "enabled", "budget_tokens": 10000})),
        false,
        Some(json!({"type": "enabled", "budget_tokens": 10000})),
    )]
    #[case::flag_off_keeps_callers_display(
        Some(json!({"type": "enabled", "display": "omitted"})),
        false,
        Some(json!({"type": "enabled", "display": "omitted"})),
    )]
    #[case::no_thinking(None, true, None)]
    #[case::non_object_thinking(Some(json!("enabled")), true, Some(json!("enabled")))]
    #[case::unknown_type(
        Some(json!({"type": "future"})),
        true,
        Some(json!({"type": "future", "display": "summarized"})),
    )]
    fn reasoning_auto_summary_marks_active_thinking_as_summarized(
        #[case] thinking: Option<Value>,
        #[case] enabled: bool,
        #[case] expected: Option<Value>,
    ) {
        let thinking = thinking.map(|thinking| serde_json::from_value(thinking).unwrap());
        assert_eq!(
            with_reasoning_auto_summary(thinking, enabled)
                .map(|thinking| serde_json::to_value(thinking).unwrap()),
            expected
        );
    }

    #[test]
    fn shaping_cleans_messages_metadata_and_thinking() {
        let sanitized = shape_anthropic_messages_request(
            request(json!({
                "model": "m",
                "messages": [{"role": "assistant", "content": [
                    {"type": "text", "text": ""},
                    {"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {}}
                ]}],
                "metadata": {"user_id": "u", "trace_id": "t"},
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "safeguards": [{"type": "dangerous_tool_use"}]
            })),
            MessagesShapeOptions {
                reasoning_auto_summary: true,
                presanitized: false,
                drops_unsupported_params: false,
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(sanitized).unwrap(),
            json!({
                "model": "m",
                "messages": [{"role": "assistant", "content": [
                    {"type": "tool_use", "id": "functions_Bash_0", "name": "Bash", "input": {}}
                ]}],
                "metadata": {"user_id": "u"},
                "thinking": {"type": "enabled", "budget_tokens": 1024, "display": "summarized"},
                "safeguards": [{"type": "dangerous_tool_use"}]
            })
        );
    }

    #[rstest]
    #[case::sanitized(
        false,
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "functions_Bash_0", "name": "Bash", "input": {}}
            ]}
        ])
    )]
    #[case::presanitized(
        true,
        json!([
            {"role": "user", "content": "hi"},
            {"role": "user", "content": [{"type": "text", "text": 5}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": 5},
                {"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {}}
            ]}
        ])
    )]
    fn shaping_rewrites_a_message_that_did_not_parse(
        #[case] presanitized: bool,
        #[case] expected: Value,
    ) {
        let shaped = shape_anthropic_messages_request(
            request(json!({"model": "m", "messages": [
                {"role": "user", "content": "hi"},
                {"role": "user", "content": [{"type": "text", "text": 5}]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": 5},
                    {"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {}, "provider_specific_fields": {"x": 1}}
                ]}
            ]})),
            MessagesShapeOptions {
                reasoning_auto_summary: false,
                presanitized,
                drops_unsupported_params: true,
            },
        )
        .unwrap();
        assert_eq!(serde_json::to_value(shaped).unwrap()["messages"], expected);
    }

    type Shaping = fn(MessagesRequest, MessagesShapeOptions) -> Result<MessagesRequest, Error>;

    #[rstest]
    #[case::shared_shaping_rewrites(
        shape_anthropic_messages_request,
        "functions.Bash:0",
        "functions_Bash_0"
    )]
    #[case::keeping_shaping_keeps(
        shape_anthropic_messages_request_keeping_tool_use_ids,
        "functions.Bash:0",
        "functions.Bash:0"
    )]
    #[case::keeping_shaping_fills_an_empty_id(
        shape_anthropic_messages_request_keeping_tool_use_ids,
        "",
        "tool_use_id"
    )]
    fn only_the_keeping_shaping_sends_non_empty_tool_use_ids_unchanged(
        #[case] shape: Shaping,
        #[case] sent: &str,
        #[case] id: &str,
    ) {
        let shaped = shape(
            request(json!({"model": "kimi-k2", "messages": [
                {"role": "assistant", "content": [
                    {"type": "text", "text": ""},
                    {"type": "tool_use", "id": sent, "name": "Bash", "input": {}, "provider_specific_fields": {"x": 1}}
                ]},
                {"role": "user", "content": [
                    {"type": "text", "text": "Note.", "id": 5},
                    {"type": "tool_result", "tool_use_id": sent, "content": "ok"}
                ]}
            ]})),
            MessagesShapeOptions {
                reasoning_auto_summary: false,
                presanitized: false,
                drops_unsupported_params: false,
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(shaped).unwrap()["messages"],
            json!([
                {"role": "assistant", "content": [{"type": "tool_use", "id": id, "name": "Bash", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "text", "text": "Note.", "id": 5},
                    {"type": "tool_result", "tool_use_id": id, "content": "ok"}
                ]}
            ])
        );
    }

    #[test]
    fn sanitizing_tool_use_ids_rewrites_parsed_and_unparsed_messages_and_nothing_else() {
        let sanitized = with_sanitized_tool_use_ids(request(json!({"model": "m", "messages": [
            {"role": "assistant", "content": [
                {"type": "text", "text": ""},
                {"type": "server_tool_use", "id": "srv.1", "name": "web_search", "input": {}}
            ]},
            {"role": "user", "content": [
                {"type": "text", "text": 5},
                {"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "ok"}
            ]}
        ]})));
        assert_eq!(
            serde_json::to_value(sanitized).unwrap()["messages"],
            json!([
                {"role": "assistant", "content": [
                    {"type": "text", "text": ""},
                    {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "text", "text": 5},
                    {"type": "tool_result", "tool_use_id": "functions_Bash_0", "content": "ok"}
                ]}
            ])
        );
    }

    #[rstest]
    #[case::blank_text(json!([{"type": "text", "text": "  "}]))]
    #[case::missing_text(json!([{"type": "text"}]))]
    fn shaping_that_strips_every_message_leaves_the_empty_request_for_the_provider(
        #[case] blocks: Value,
        #[values(false, true)] drops_unsupported_params: bool,
    ) {
        let shaped = shape_anthropic_messages_request(
            request(json!({"model": "m", "messages": [
                {"role": "user", "content": blocks},
                {"role": "assistant", "content": [{"type": "text", "text": null}]}
            ]})),
            MessagesShapeOptions {
                reasoning_auto_summary: false,
                presanitized: false,
                drops_unsupported_params,
            },
        )
        .unwrap();
        assert_eq!(serde_json::to_value(shaped).unwrap()["messages"], json!([]));
    }

    #[rstest]
    fn a_user_s_non_string_text_is_a_request_error_naming_the_sent_index_without_drop_params(
        #[values(false, true)] presanitized: bool,
    ) {
        let content = json!([
            {"type": "text", "text": ""},
            {"type": "text", "text": null},
            {"type": "text", "text": "hi"}
        ]);
        let shape = |drops_unsupported_params| {
            shape_anthropic_messages_request(
                request(json!({"model": "m", "messages": [
                    {"role": "assistant", "content": [{"type": "text", "text": null}]},
                    {"role": "user", "content": content}
                ]})),
                MessagesShapeOptions {
                    reasoning_auto_summary: false,
                    presanitized,
                    drops_unsupported_params,
                },
            )
        };
        let Err(Error::InvalidRequest(detail)) = shape(false) else {
            panic!("a non-string user text must be a request error without drop_params");
        };
        assert_eq!(
            detail.to_string(),
            "messages.1.content.1.text: Input should be a valid string"
        );
        assert!(shape(true).is_ok());
    }

    #[rstest]
    fn a_non_string_system_text_is_a_request_error_naming_its_index_without_drop_params(
        #[values(false, true)] presanitized: bool,
        #[values(json!(null), json!(5))] text: Value,
    ) {
        let shape = |drops_unsupported_params| {
            shape_anthropic_messages_request(
                request(json!({"model": "m", "system": [
                    {"type": "text", "text": "be terse"},
                    {"type": "text", "text": text}
                ], "messages": [{"role": "user", "content": "hi"}]})),
                MessagesShapeOptions {
                    reasoning_auto_summary: false,
                    presanitized,
                    drops_unsupported_params,
                },
            )
        };
        let Err(Error::InvalidRequest(detail)) = shape(false) else {
            panic!("a non-string system text must be a request error without drop_params");
        };
        assert_eq!(
            detail.to_string(),
            "system.1.text: Input should be a valid string"
        );
        assert!(shape(true).is_ok());
    }

    #[rstest]
    fn a_non_string_user_text_is_named_before_a_non_string_system_text(
        #[values(false, true)] presanitized: bool,
    ) {
        let shaped = shape_anthropic_messages_request(
            request(json!({"model": "m", "system": [
                {"type": "text", "text": "be terse"},
                {"type": "text", "text": null}
            ], "messages": [{"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "text", "text": null}
            ]}]})),
            MessagesShapeOptions {
                reasoning_auto_summary: false,
                presanitized,
                drops_unsupported_params: false,
            },
        );
        let Err(Error::InvalidRequest(detail)) = shaped else {
            panic!("a non-string user text must be a request error without drop_params");
        };
        assert_eq!(
            detail.to_string(),
            "messages.0.content.1.text: Input should be a valid string"
        );
    }

    #[rstest]
    fn a_non_string_tool_result_text_is_forwarded_as_sent_without_drop_params(
        #[values(false, true)] presanitized: bool,
    ) {
        let tool_result = json!({"type": "tool_result", "tool_use_id": "toolu_1", "content": [
            {"type": "text", "text": "ok"}, {"type": "text", "text": 5}
        ]});
        let shaped = shape_anthropic_messages_request(
            request(json!({"model": "m", "messages": [
                {"role": "user", "content": [tool_result.clone()]}
            ]})),
            MessagesShapeOptions {
                reasoning_auto_summary: false,
                presanitized,
                drops_unsupported_params: false,
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(shaped).unwrap()["messages"],
            json!([{"role": "user", "content": [tool_result]}])
        );
    }

    #[test]
    fn presanitized_shaping_keeps_blocks_and_strips_only_provider_fields() {
        let messages = json!([{"role": "user", "content": [
            {"type": "text", "text": " ", "cache_control": {"type": "ephemeral"}},
            {"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "ok", "provider_specific_fields": {"x": 1}}
        ]}]);
        let sanitized = shape_anthropic_messages_request(
            request(json!({"model": "m", "messages": messages})),
            MessagesShapeOptions {
                reasoning_auto_summary: false,
                presanitized: true,
                drops_unsupported_params: false,
            },
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(sanitized).unwrap(),
            json!({"model": "m", "messages": [{"role": "user", "content": [
                {"type": "text", "text": " ", "cache_control": {"type": "ephemeral"}},
                {"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "ok"}
            ]}]})
        );
    }
}
