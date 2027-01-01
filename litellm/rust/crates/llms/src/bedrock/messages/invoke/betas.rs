use std::collections::BTreeSet;

use litellm_llms_types::providers::anthropic::{AnthropicBeta, BETA_HEADER, BetaProvider, BetaSet};
use litellm_python_compat::truthy::json_truthy;
use serde_json::Value;

use crate::{
    Error, ErrorDetail,
    anthropic::beta_headers::{BetaPolicy, on_loaded_config},
    base_llm::{
        auth::Headers,
        messages::context::{MessagesModelCapabilities, MessagesTransformContext},
    },
};

use super::request::{Body, InvokeRequestSettings};

const PER_TURN_CONTROL: &str = "per-turn-control-2026-07-01";
const THINKING_TOKEN_COUNT: &str = "thinking-token-count-2026-05-13";
const SERVER_SIDE_FALLBACK: &str = "server-side-fallback-2026-06-01";
const FALLBACK_CREDIT_2026_06_01: &str = "fallback-credit-2026-06-01";
const FALLBACK_CREDIT_2026_07_01: &str = "fallback-credit-2026-07-01";
const DANGEROUS_TOOL_USE: &str = "dangerous-tool-use-2026-09-03";
const TASK_BUDGETS: &str = "task-budgets-2026-03-13";
const TOOL_SEARCH_TOOL: &str = "tool-search-tool-2025-10-19";
const ADVANCED_TOOL_USE: &str = "advanced-tool-use-2025-11-20";
const TOOL_EXAMPLES: &str = "tool-examples-2025-10-29";
const COMPACT_2026_09_04: &str = "compact-2026-09-04";
const THINKING_BINDING_CONTROLS: &str = "thinking-binding-controls-2026-08-01";
const THINKING_DISPLAY_UPDATES: &str = "thinking-display-updates-2026-08-18";
const MID_CONVERSATION_OUTPUT_CONFIG: &str = "mid-conversation-output-config-2026-07-01";
const MID_CONVERSATION_TOOL_CHANGES: &str = "mid-conversation-tool-changes-2026-07-01";
const PROGRAMMATIC_CALLER: &str = "code_execution_20250825";
const TOOL_SEARCH_TYPES: [&str; 2] = [
    "tool_search_tool_regex_20251119",
    "tool_search_tool_bm25_20251119",
];
pub(crate) const BEDROCK_INVOKE_CONTEXT_MANAGEMENT_EDITS: [(&str, &str); 2] = [
    ("compact_20260112", "compact-2026-01-12"),
    ("clear_tool_uses_20250919", "context-management-2025-06-27"),
];
const COMPUTER_TOOL_BETAS: [(&str, &str); 3] = [
    ("computer_20251124", "computer-use-2025-11-24"),
    ("computer_20250124", "computer-use-2025-01-24"),
    ("computer_20241022", "computer-use-2024-10-22"),
];
const OPUS_4_5_EFFORT_PATTERNS: [&str; 2] = ["opus-4-5", "opus_4_5"];

fn is_dangerous_tool_use(beta: &str) -> bool {
    beta.parse::<AnthropicBeta>()
        .unwrap_or_else(|never| match never {})
        .is_dangerous_tool_use()
}

fn on_provider(beta: &str, provider: BetaProvider) -> Option<String> {
    on_loaded_config(
        &beta
            .parse::<AnthropicBeta>()
            .unwrap_or_else(|never| match never {}),
        provider,
    )
    .map(|beta| beta.as_str().to_string())
}

/// Port of Python's `model_specific_anthropic_betas`.
fn model_specific_anthropic_betas(
    capabilities: &MessagesModelCapabilities,
) -> BTreeSet<&'static str> {
    let bedrock = &capabilities.bedrock;
    [
        (PER_TURN_CONTROL, bedrock.supports_per_turn_control),
        (THINKING_TOKEN_COUNT, bedrock.supports_thinking_token_count),
        (
            FALLBACK_CREDIT_2026_06_01,
            bedrock.supports_server_side_fallback,
        ),
        (
            FALLBACK_CREDIT_2026_07_01,
            bedrock.supports_server_side_fallback,
        ),
    ]
    .into_iter()
    .filter_map(|(beta, supported)| supported.then_some(beta))
    .collect()
}

fn header_value<'a>(headers: &'a Headers, name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}

fn user_betas(headers: &Headers) -> BTreeSet<String> {
    let Some(header) = header_value(headers, BETA_HEADER).filter(|value| !value.is_empty()) else {
        return BTreeSet::new();
    };
    if header.starts_with('[')
        && header.ends_with(']')
        && let Ok(Value::Array(values)) = serde_json::from_str::<Value>(header)
    {
        return values
            .iter()
            .map(|value| match value {
                Value::String(text) => text.trim().to_string(),
                other => other.to_string(),
            })
            .filter(|value| !value.is_empty())
            .collect();
    }
    header
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .collect()
}

fn is_dangerous_tool_use_other_than_the_default(beta: &str) -> bool {
    beta != DANGEROUS_TOOL_USE && is_dangerous_tool_use(beta)
}

pub(super) fn without_dangerous_tool_use_betas_other_than_the_default(headers: Headers) -> Headers {
    headers
        .into_iter()
        .filter_map(|(name, value)| {
            if !name.eq_ignore_ascii_case(BETA_HEADER) {
                return Some((name, value));
            }
            let kept = value
                .split(',')
                .map(str::trim)
                .filter(|beta| {
                    !beta.is_empty() && !is_dangerous_tool_use_other_than_the_default(beta)
                })
                .collect::<Vec<_>>()
                .join(",");
            (!kept.is_empty()).then_some((name, kept))
        })
        .collect()
}

fn tools(value: Option<&Value>) -> &[Value] {
    match value {
        Some(Value::Array(tools)) => tools,
        _ => &[],
    }
}

fn tool_type(tool: &Value) -> Option<&str> {
    tool.get("type").and_then(Value::as_str)
}

fn lists_programmatic_caller(value: Option<&Value>) -> bool {
    matches!(value, Some(Value::Array(callers)) if callers.iter().any(|caller| caller.as_str() == Some(PROGRAMMATIC_CALLER)))
}

fn programmatic_tool_calling_used(tools: &[Value]) -> bool {
    tools.iter().any(|tool| {
        lists_programmatic_caller(tool.get("allowed_callers"))
            || lists_programmatic_caller(
                tool.get("function")
                    .and_then(|function| function.get("allowed_callers")),
            )
    })
}

fn non_empty_list(value: Option<&Value>) -> bool {
    matches!(value, Some(Value::Array(items)) if !items.is_empty())
}

fn input_examples_used(tools: &[Value]) -> bool {
    tools.iter().any(|tool| {
        non_empty_list(tool.get("input_examples"))
            || non_empty_list(
                tool.get("function")
                    .and_then(|function| function.get("input_examples")),
            )
    })
}

fn eager_input_streaming_flag(tool: &Value) -> Result<Option<bool>, Error> {
    let Value::Object(tool) = tool else {
        return Ok(None);
    };
    let strict_bool = |value: Option<&Value>| match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(Error::InvalidRequest(ErrorDetail::Expected {
            subject: "eager_input_streaming",
            expected: "a boolean",
        })),
    };
    let top_level = strict_bool(tool.get("eager_input_streaming"))?;
    let function = match tool.get("function") {
        None | Some(Value::Null) => None,
        Some(Value::Object(function)) => strict_bool(function.get("eager_input_streaming"))?,
        Some(_) => {
            return Err(Error::InvalidRequest(ErrorDetail::Expected {
                subject: "eager_input_streaming",
                expected: "a boolean",
            }));
        }
    };
    Ok(top_level.or(function))
}

fn eager_input_streaming_used(tools: &[Value]) -> Result<bool, Error> {
    tools.iter().try_fold(false, |used, tool| {
        Ok(eager_input_streaming_flag(tool)? == Some(true) || used)
    })
}

fn effort_used(params: &Body, model: &str, capabilities: &MessagesModelCapabilities) -> bool {
    if params.is_empty() || capabilities.bedrock.supports_adaptive_thinking {
        return false;
    }
    let lowered = model.to_lowercase();
    let opus_4_5_effort = OPUS_4_5_EFFORT_PATTERNS
        .iter()
        .any(|pattern| lowered.contains(pattern))
        && params
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .is_some_and(|effort| !effort.is_empty());
    let output_config_effort = params
        .get("output_config")
        .and_then(|output_config| output_config.get("effort"))
        .and_then(Value::as_str)
        .is_some_and(|effort| !effort.is_empty());
    opus_4_5_effort || output_config_effort
}

fn system_messages(messages: &[Value]) -> impl Iterator<Item = &Value> {
    messages
        .iter()
        .filter(|message| message.get("role").and_then(Value::as_str) == Some("system"))
}

fn mid_conversation_tool_change_used(messages: &[Value]) -> bool {
    system_messages(messages).any(|message| {
        tools(message.get("content")).iter().any(|block| {
            matches!(tool_type(block), Some("tool_addition" | "tool_removal"))
                && block.get("tool").and_then(tool_type) == Some("tool_reference")
        })
    })
}

fn thinking_betas(thinking: Option<&Value>) -> impl Iterator<Item = &'static str> {
    let display = super::request::is_thinking_display_updates_used(thinking)
        .then_some(THINKING_DISPLAY_UPDATES);
    let binding =
        matches!(thinking, Some(Value::Object(thinking)) if thinking.contains_key("block_binding"))
            .then_some(THINKING_BINDING_CONTROLS);
    display.into_iter().chain(binding)
}

fn carries_signed_compaction_block(messages: &[Value]) -> bool {
    messages
        .iter()
        .flat_map(|message| tools(message.get("content")))
        .any(|block| {
            tool_type(block) == Some("compaction")
                && block
                    .get("signature")
                    .and_then(Value::as_str)
                    .is_some_and(|signature| !signature.is_empty())
        })
}

/// Port of Python's `_filter_context_management_for_bedrock_invoke`.
fn filter_context_management_for_bedrock_invoke(
    body: &mut Body,
    betas: &mut BTreeSet<String>,
    supported: &[(&str, &'static str)],
) {
    let Some(Value::Object(context_management)) = body.get("context_management") else {
        return;
    };
    let Some(Value::Array(edits)) = context_management.get("edits") else {
        body.shift_remove("context_management");
        return;
    };
    let retained: Vec<(Value, &'static str)> = edits
        .iter()
        .filter_map(|edit| {
            let edit_type = edit.as_object()?.get("type")?.as_str()?;
            supported
                .iter()
                .find(|(supported, _)| *supported == edit_type)
                .map(|(_, beta)| (edit.clone(), *beta))
        })
        .collect();
    if retained.is_empty() {
        body.shift_remove("context_management");
        return;
    }
    let mut filtered = context_management.clone();
    betas.extend(retained.iter().map(|(_, beta)| (*beta).to_string()));
    filtered.insert(
        "edits".into(),
        Value::Array(retained.into_iter().map(|(edit, _)| edit).collect()),
    );
    body.insert("context_management".into(), Value::Object(filtered));
}

/// Port of the handler's `update_headers_with_filtered_beta`, keeping
/// `model_specific_anthropic_betas`.
fn update_headers_with_filtered_beta(headers: Headers, keep: &BTreeSet<&'static str>) -> Headers {
    BetaPolicy::Filter(BetaProvider::Bedrock).apply_keeping(
        headers,
        &keep
            .iter()
            .map(|beta| {
                beta.parse::<AnthropicBeta>()
                    .unwrap_or_else(|never| match never {})
            })
            .collect::<BetaSet>(),
    )
}

/// Port of Python's `AnthropicModelInfo.get_anthropic_beta_list` for `custom_llm_provider="bedrock"`.
fn get_anthropic_beta_list(
    body: &Body,
    params: &Body,
    model: &str,
    capabilities: &MessagesModelCapabilities,
    outgoing_tools: &[Value],
    messages: &[Value],
) -> BTreeSet<String> {
    let mut betas = BTreeSet::new();
    if effort_used(params, model, capabilities) {
        betas.insert("effort-2025-11-24".into());
    }
    if let Some(beta) = outgoing_tools
        .iter()
        .find_map(|tool| tool_type(tool).filter(|kind| kind.starts_with("computer_")))
        .and_then(|kind| COMPUTER_TOOL_BETAS.iter().find(|(tool, _)| *tool == kind))
        .map(|(_, beta)| *beta)
    {
        betas.insert(beta.into());
    }
    if params.get("mcp_servers").is_some_and(json_truthy) {
        betas.insert("mcp-client-2025-04-04".into());
    }
    if messages.iter().any(|message| {
        message
            .as_object()
            .is_some_and(|message| message.contains_key("output_config"))
    }) {
        betas.insert(MID_CONVERSATION_OUTPUT_CONFIG.into());
    }
    betas.extend(thinking_betas(body.get("thinking")).map(str::to_string));
    if mid_conversation_tool_change_used(messages) {
        betas.insert(MID_CONVERSATION_TOOL_CHANGES.into());
    }
    betas
}

/// Port of Python's `_add_compaction_beta_for_bedrock_invoke`.
fn add_compaction_beta_for_bedrock_invoke(
    body: &Body,
    messages: &[Value],
    betas: &mut BTreeSet<String>,
) {
    if body.get("compaction").is_some_and(Value::is_object)
        || carries_signed_compaction_block(messages)
    {
        betas.insert(COMPACT_2026_09_04.into());
    }
}

/// Port of Python's `_get_tool_search_beta_header_for_bedrock`.
fn get_tool_search_beta_header_for_bedrock(
    capabilities: &MessagesModelCapabilities,
    tool_search_used: bool,
    programmatic_tool_calling_used: bool,
    input_examples_used: bool,
    betas: &mut BTreeSet<String>,
) {
    if tool_search_used && !(programmatic_tool_calling_used || input_examples_used) {
        betas.remove(ADVANCED_TOOL_USE);
        if capabilities.bedrock.supports_tool_search {
            betas.insert(TOOL_SEARCH_TOOL.into());
        }
    }
}

/// Bedrock answers 400 "invalid beta flag" to the task budgets beta on a Claude that has no task
/// budgets, so the beta is kept only next to the `output_config.task_budget` it unlocks.
fn carries_task_budget(body: &Body) -> bool {
    body.get("output_config")
        .and_then(|output_config| output_config.get("task_budget"))
        .is_some_and(|task_budget| !task_budget.is_null())
}

/// Port of Python's `_get_bedrock_invoke_anthropic_beta_headers`.
pub(super) fn get_bedrock_invoke_anthropic_beta_headers(
    body: &mut Body,
    params: &Body,
    headers: Headers,
    model: &str,
    context: &MessagesTransformContext,
    injected_thinking: bool,
    settings: &InvokeRequestSettings,
) -> Result<(Vec<String>, Headers), Error> {
    let capabilities = &context.thinking.capabilities;
    let mut keep = model_specific_anthropic_betas(capabilities);
    if settings.keeps_task_budgets_beta_with_a_task_budget && carries_task_budget(body) {
        keep.insert(TASK_BUDGETS);
    }
    let headers = if settings.filters_caller_betas {
        update_headers_with_filtered_beta(headers, &keep)
    } else {
        headers
    };
    let user = user_betas(&headers);
    let mut betas = user.clone();
    let outgoing_tools = tools(body.get("tools")).to_vec();
    let messages = tools(body.get("messages")).to_vec();
    betas.extend(get_anthropic_beta_list(
        body,
        params,
        model,
        capabilities,
        &outgoing_tools,
        &messages,
    ));
    if injected_thinking && settings.adds_interleaved_beta_for_injected_thinking {
        betas.insert("interleaved-thinking-2025-05-14".into());
    }
    if eager_input_streaming_used(&outgoing_tools)? {
        betas.insert("fine-grained-tool-streaming-2025-05-14".into());
    }
    let carries_safeguards = params
        .get("safeguards")
        .is_some_and(|safeguards| !safeguards.is_null());
    if carries_safeguards && !user.iter().any(|beta| is_dangerous_tool_use(beta)) {
        betas.insert(DANGEROUS_TOOL_USE.into());
    } else if !carries_safeguards && settings.drops_dangerous_tool_use_beta_without_safeguards {
        betas.retain(|beta| !is_dangerous_tool_use(beta));
    }
    filter_context_management_for_bedrock_invoke(
        body,
        &mut betas,
        settings.context_management_edits,
    );
    add_compaction_beta_for_bedrock_invoke(body, &messages, &mut betas);
    let tool_search_used = outgoing_tools
        .iter()
        .any(|tool| tool_type(tool).is_some_and(|kind| TOOL_SEARCH_TYPES.contains(&kind)));
    get_tool_search_beta_header_for_bedrock(
        capabilities,
        tool_search_used,
        programmatic_tool_calling_used(&outgoing_tools),
        input_examples_used(&outgoing_tools),
        &mut betas,
    );
    if betas.contains(TOOL_SEARCH_TOOL) {
        betas.insert(TOOL_EXAMPLES.into());
    }
    let model_supported = user.iter().filter(|beta| keep.contains(beta.as_str()));
    let filtered: BTreeSet<String> = betas
        .iter()
        .filter_map(|beta| on_provider(beta, settings.beta_headers_provider))
        .chain(model_supported.cloned())
        .collect();
    let dropped: Vec<&String> = user
        .iter()
        .filter(|beta| {
            !keep.contains(beta.as_str())
                && on_provider(beta, settings.beta_headers_provider).is_none()
        })
        .collect();
    if !dropped.is_empty() {
        tracing::warn!(
            "Bedrock Invoke: dropping unsupported anthropic-beta values from client headers: {dropped:?}. Bedrock has no mapping entry for these; forwarding them would cause a 400."
        );
    }
    Ok((
        without_unsupported_server_side_fallback(filtered, model, context)
            .into_iter()
            .collect(),
        headers,
    ))
}

fn without_unsupported_server_side_fallback(
    betas: BTreeSet<String>,
    model: &str,
    context: &MessagesTransformContext,
) -> BTreeSet<String> {
    if !betas.contains(SERVER_SIDE_FALLBACK)
        || !context.drops_unsupported_params
        || context
            .thinking
            .capabilities
            .bedrock
            .supports_server_side_fallback
    {
        return betas;
    }
    tracing::warn!(
        "Dropping the {SERVER_SIDE_FALLBACK} beta for model={model} (drop_params=True): neither its model_info nor the model cost map lists server-side fallback support for it. Set model_info.supports_server_side_fallback: true on a deployment whose model supports it."
    );
    betas
        .into_iter()
        .filter(|beta| beta != SERVER_SIDE_FALLBACK)
        .collect()
}

#[cfg(test)]
mod tests {
    use litellm_llms_types::formats::messages::MessagesRequest;
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::{
        base_llm::messages::{
            context::{BedrockCapabilities, MessagesTransformContext},
            transformation::MessagesDialect,
        },
        bedrock::messages::invoke::transformation::BedrockInvokeMessagesConfig,
    };

    fn sent_with_headers(
        params: Value,
        capabilities: MessagesModelCapabilities,
        headers: Headers,
        drop_params: bool,
    ) -> (Value, Headers) {
        let mut request = json!({
            "model": "anthropic.claude-3-haiku-20240307-v1:0",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
            "max_tokens": 128,
        });
        request
            .as_object_mut()
            .unwrap()
            .extend(params.as_object().unwrap().clone());
        let request: MessagesRequest = serde_json::from_value(request).unwrap();
        let context = MessagesTransformContext {
            drops_unsupported_params: drop_params,
            ..MessagesTransformContext::new(capabilities, drop_params)
        };
        let (request, headers) = BedrockInvokeMessagesConfig
            .finalize_request(request, headers, &context)
            .unwrap();
        (serde_json::to_value(request).unwrap(), headers)
    }

    fn sent(
        params: Value,
        capabilities: MessagesModelCapabilities,
        header: Option<&str>,
        drop_params: bool,
    ) -> (Value, Headers) {
        let headers = header
            .map(|value| vec![("anthropic-beta".to_string(), value.to_string())])
            .unwrap_or_default();
        sent_with_headers(params, capabilities, headers, drop_params)
    }

    fn beta_header(headers: &Headers) -> Option<&str> {
        header_value(headers, BETA_HEADER)
    }

    fn betas(
        params: Value,
        capabilities: MessagesModelCapabilities,
        header: Option<&str>,
    ) -> Value {
        sent(params, capabilities, header, false)
            .0
            .get("anthropic_beta")
            .cloned()
            .unwrap_or(Value::Null)
    }

    fn bedrock(bedrock: BedrockCapabilities) -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            bedrock,
            ..MessagesModelCapabilities::default()
        }
    }

    #[rstest]
    #[case::unlisted_beta_dropped("advisor-tool-2026-03-01,context-1m-2025-08-07", json!(["context-1m-2025-08-07"]))]
    #[case::aliased_beta_renamed("advanced-tool-use-2025-11-20", json!(["tool-search-tool-2025-10-19"]))]
    #[case::unknown_beta_dropped("not-a-real-beta-2099-01-01", Value::Null)]
    #[case::dangerous_tool_use_dropped_without_safeguards(
        "dangerous-tool-use-2026-09-03,interleaved-thinking-2025-05-14",
        json!(["interleaved-thinking-2025-05-14"])
    )]
    #[case::newer_dangerous_tool_use_dropped_without_safeguards(
        "dangerous-tool-use-2099-01-01,context-1m-2025-08-07",
        json!(["context-1m-2025-08-07"])
    )]
    #[case::every_dangerous_tool_use_dropped_without_safeguards(
        "dangerous-tool-use-2026-09-03,dangerous-tool-use-2099-01-01",
        Value::Null
    )]
    fn user_betas_go_through_the_bedrock_column(#[case] header: &str, #[case] expected: Value) {
        assert_eq!(
            betas(
                json!({}),
                MessagesModelCapabilities::default(),
                Some(header)
            ),
            expected
        );
    }

    #[rstest]
    #[case::sent_with_the_budget(
        json!({"output_config": {"task_budget": {"type": "tokens", "total": 20000}}}),
        json!(["task-budgets-2026-03-13"])
    )]
    #[case::dropped_without_the_budget(
        json!({"output_config": {"effort": "low"}}),
        Value::Null
    )]
    #[case::dropped_without_output_config(json!({}), Value::Null)]
    fn task_budgets_beta_goes_out_only_with_a_task_budget(
        #[case] params: Value,
        #[case] expected: Value,
    ) {
        assert_eq!(
            betas(
                params,
                bedrock(BedrockCapabilities {
                    supports_output_config: true,
                    ..BedrockCapabilities::default()
                }),
                Some("task-budgets-2026-03-13")
            ),
            expected
        );
    }

    #[rstest]
    #[case::with_tool_changes_beta(
        "mid-conversation-tool-changes-2026-07-01,inline-tools-2026-09-15"
    )]
    #[case::inline_tools_beta_alone("inline-tools-2026-09-15")]
    fn inline_tool_definitions_reach_bedrock_with_the_inline_tools_beta(#[case] header: &str) {
        let tool_definition = json!({
            "type": "tool_addition",
            "tool": {
                "type": "tool_definition",
                "definition": {"name": "lookup", "input_schema": {"type": "object"}}
            }
        });
        let (body, _) = sent(
            json!({"messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "system", "content": [tool_definition.clone()]},
                {"role": "user", "content": [{"type": "text", "text": "Use lookup"}]},
            ]}),
            MessagesModelCapabilities {
                supports_mid_conversation_system: true,
                ..MessagesModelCapabilities::default()
            },
            Some(header),
            true,
        );
        assert!(
            body["anthropic_beta"]
                .as_array()
                .unwrap()
                .contains(&json!("inline-tools-2026-09-15"))
        );
        assert_eq!(body["messages"][2]["content"][0], tool_definition);
    }

    #[rstest]
    #[case::client_sends_beta(
        "dangerous-tool-use-2026-09-03,interleaved-thinking-2025-05-14",
        json!(["dangerous-tool-use-2026-09-03", "interleaved-thinking-2025-05-14"])
    )]
    #[case::client_omits_beta(
        "interleaved-thinking-2025-05-14",
        json!(["dangerous-tool-use-2026-09-03", "interleaved-thinking-2025-05-14"])
    )]
    #[case::client_sends_a_newer_beta(
        "dangerous-tool-use-2099-01-01",
        json!(["dangerous-tool-use-2099-01-01"])
    )]
    #[case::client_sends_a_newer_beta_beside_another(
        "dangerous-tool-use-2099-01-01,context-1m-2025-08-07",
        json!(["context-1m-2025-08-07", "dangerous-tool-use-2099-01-01"])
    )]
    #[case::client_sends_both_betas(
        "dangerous-tool-use-2099-01-01,dangerous-tool-use-2026-09-03",
        json!(["dangerous-tool-use-2026-09-03", "dangerous-tool-use-2099-01-01"])
    )]
    fn safeguards_carry_the_dangerous_tool_use_beta(#[case] header: &str, #[case] expected: Value) {
        let (body, _) = sent(
            json!({"safeguards": {"mode": "block"}}),
            MessagesModelCapabilities::default(),
            Some(header),
            false,
        );
        assert_eq!(body["anthropic_beta"], expected);
        assert_eq!(body["safeguards"], json!({"mode": "block"}));
    }

    #[rstest]
    #[case::flagged(
        true,
        json!(["thinking-token-count-2026-05-13"]),
        Some("thinking-token-count-2026-05-13")
    )]
    #[case::not_flagged(false, Value::Null, None)]
    fn thinking_token_count_is_kept_only_where_the_model_flags_it(
        #[case] supports_thinking_token_count: bool,
        #[case] expected: Value,
        #[case] header: Option<&str>,
    ) {
        let (body, headers) = sent(
            json!({}),
            bedrock(BedrockCapabilities {
                supports_thinking_token_count,
                ..BedrockCapabilities::default()
            }),
            Some("thinking-token-count-2026-05-13"),
            false,
        );
        assert_eq!(
            body.get("anthropic_beta").cloned().unwrap_or(Value::Null),
            expected
        );
        assert_eq!(
            headers
                .iter()
                .find(|(name, _)| name == "anthropic-beta")
                .map(|(_, value)| value.as_str()),
            header
        );
    }

    #[rstest]
    #[case::supported(
        true,
        json!(["fallback-credit-2026-06-01", "fallback-credit-2026-07-01"]),
        Some("fallback-credit-2026-06-01,fallback-credit-2026-07-01")
    )]
    #[case::unsupported(false, Value::Null, None)]
    fn fallback_credit_betas_are_kept_only_where_the_model_takes_fallback_betas(
        #[case] supports_server_side_fallback: bool,
        #[case] expected: Value,
        #[case] header: Option<&str>,
    ) {
        let (body, headers) = sent(
            json!({}),
            bedrock(BedrockCapabilities {
                supports_server_side_fallback,
                ..BedrockCapabilities::default()
            }),
            Some("fallback-credit-2026-06-01,fallback-credit-2026-07-01"),
            false,
        );
        assert_eq!(
            body.get("anthropic_beta").cloned().unwrap_or(Value::Null),
            expected
        );
        assert_eq!(
            headers
                .iter()
                .find(|(name, _)| name == "anthropic-beta")
                .map(|(_, value)| value.as_str()),
            header
        );
    }

    #[rstest]
    #[case::flagged(true, json!(["per-turn-control-2026-07-01"]), Some("per-turn-control-2026-07-01"))]
    #[case::not_flagged(false, Value::Null, None)]
    fn per_turn_control_is_kept_only_where_the_model_flags_it(
        #[case] supports_per_turn_control: bool,
        #[case] expected: Value,
        #[case] header: Option<&str>,
    ) {
        let (body, headers) = sent(
            json!({}),
            bedrock(BedrockCapabilities {
                supports_per_turn_control,
                ..BedrockCapabilities::default()
            }),
            Some("per-turn-control-2026-07-01"),
            false,
        );
        assert_eq!(
            body.get("anthropic_beta").cloned().unwrap_or(Value::Null),
            expected
        );
        assert_eq!(beta_header(&headers), header);
    }

    #[rstest]
    #[case::default_beside_another_with_safeguards(
        json!({"safeguards": {"mode": "block"}}),
        "anthropic-beta",
        "dangerous-tool-use-2026-09-03,context-1m-2025-08-07",
        json!(["context-1m-2025-08-07", "dangerous-tool-use-2026-09-03"]),
        Some("context-1m-2025-08-07,dangerous-tool-use-2026-09-03")
    )]
    #[case::newer_beside_another_with_safeguards(
        json!({"safeguards": {"mode": "block"}}),
        "anthropic-beta",
        "dangerous-tool-use-2099-01-01,context-1m-2025-08-07",
        json!(["context-1m-2025-08-07", "dangerous-tool-use-2099-01-01"]),
        Some("context-1m-2025-08-07")
    )]
    #[case::only_a_newer_one_with_safeguards(
        json!({"safeguards": []}),
        "anthropic-beta",
        "dangerous-tool-use-2099-01-01",
        json!(["dangerous-tool-use-2099-01-01"]),
        None
    )]
    #[case::none_sent_with_safeguards(
        json!({"safeguards": {"mode": "block"}}),
        "anthropic-beta",
        "context-1m-2025-08-07",
        json!(["context-1m-2025-08-07", "dangerous-tool-use-2026-09-03"]),
        Some("context-1m-2025-08-07")
    )]
    #[case::both_with_safeguards(
        json!({"safeguards": {"mode": "block"}}),
        "anthropic-beta",
        "dangerous-tool-use-2099-01-01,dangerous-tool-use-2026-09-03,context-1m-2025-08-07",
        json!(["context-1m-2025-08-07", "dangerous-tool-use-2026-09-03", "dangerous-tool-use-2099-01-01"]),
        Some("context-1m-2025-08-07,dangerous-tool-use-2026-09-03")
    )]
    #[case::only_the_default_without_safeguards(
        json!({}),
        "anthropic-beta",
        "dangerous-tool-use-2026-09-03",
        Value::Null,
        Some("dangerous-tool-use-2026-09-03")
    )]
    #[case::newer_beside_another_without_safeguards(
        json!({}),
        "anthropic-beta",
        "dangerous-tool-use-2099-01-01,context-1m-2025-08-07",
        json!(["context-1m-2025-08-07"]),
        Some("context-1m-2025-08-07")
    )]
    #[case::only_a_newer_one_without_safeguards(
        json!({}),
        "anthropic-beta",
        "dangerous-tool-use-2099-01-01",
        Value::Null,
        None
    )]
    #[case::default_and_newer_without_safeguards(
        json!({}),
        "anthropic-beta",
        "dangerous-tool-use-2026-09-03,dangerous-tool-use-2099-01-01",
        Value::Null,
        Some("dangerous-tool-use-2026-09-03")
    )]
    #[case::capitalized_header(
        json!({}),
        "Anthropic-Beta",
        "dangerous-tool-use-2099-01-01,dangerous-tool-use-2026-09-03,context-1m-2025-08-07",
        json!(["context-1m-2025-08-07"]),
        Some("context-1m-2025-08-07,dangerous-tool-use-2026-09-03")
    )]
    fn only_the_default_dangerous_tool_use_beta_stays_in_the_header(
        #[case] params: Value,
        #[case] name: &str,
        #[case] sent: &str,
        #[case] expected_body: Value,
        #[case] expected_header: Option<&str>,
    ) {
        let (body, headers) = sent_with_headers(
            params,
            MessagesModelCapabilities::default(),
            vec![(name.to_string(), sent.to_string())],
            false,
        );
        assert_eq!(body["anthropic_beta"], expected_body);
        assert_eq!(beta_header(&headers), expected_header);
    }

    #[rstest]
    #[case::unsupported_under_drop_params(false, true, Value::Null)]
    #[case::unsupported_without_drop_params(false, false, json!(["server-side-fallback-2026-06-01"]))]
    #[case::supported_under_drop_params(true, true, json!(["server-side-fallback-2026-06-01"]))]
    fn server_side_fallback_beta_is_dropped_under_drop_params_only_where_the_model_lacks_it(
        #[case] supports_server_side_fallback: bool,
        #[case] drop_params: bool,
        #[case] expected: Value,
    ) {
        let (body, _) = sent(
            json!({}),
            bedrock(BedrockCapabilities {
                supports_server_side_fallback,
                ..BedrockCapabilities::default()
            }),
            Some("server-side-fallback-2026-06-01"),
            drop_params,
        );
        assert_eq!(
            body.get("anthropic_beta").cloned().unwrap_or(Value::Null),
            expected
        );
    }

    #[rstest]
    #[case::supported(true, json!(["tool-search-tool-2025-10-19"]))]
    #[case::unsupported(false, Value::Null)]
    fn tool_search_beta_follows_the_model_map(
        #[case] supports_tool_search: bool,
        #[case] expected: Value,
    ) {
        assert_eq!(
            betas(
                json!({"tools": [{"type": "tool_search_tool_regex_20251119", "name": "tool_search"}]}),
                bedrock(BedrockCapabilities {
                    supports_tool_search,
                    ..BedrockCapabilities::default()
                }),
                None,
            ),
            expected
        );
    }

    #[test]
    fn tool_search_with_programmatic_calling_keeps_the_users_beta() {
        assert_eq!(
            betas(
                json!({"tools": [
                    {"type": "tool_search_tool_regex_20251119", "name": "tool_search"},
                    {"name": "t", "input_schema": {"type": "object"}, "allowed_callers": ["code_execution_20250825"]},
                ]}),
                MessagesModelCapabilities::default(),
                Some("advanced-tool-use-2025-11-20"),
            ),
            json!(["tool-search-tool-2025-10-19"])
        );
    }

    #[rstest]
    #[case::computer_20250124("computer_20250124", json!(["computer-use-2025-01-24"]))]
    #[case::computer_20251124("computer_20251124", json!(["computer-use-2025-11-24"]))]
    #[case::computer_20241022_is_rejected("computer_20241022", Value::Null)]
    fn computer_tools_add_their_beta(#[case] tool_type: &str, #[case] expected: Value) {
        assert_eq!(
            betas(
                json!({"tools": [{"type": tool_type, "name": "computer", "display_width_px": 1, "display_height_px": 1}]}),
                MessagesModelCapabilities::default(),
                None,
            ),
            expected
        );
    }

    #[test]
    fn output_config_effort_adds_the_effort_beta_on_non_adaptive_models() {
        assert_eq!(
            betas(
                json!({"output_config": {"effort": "high"}}),
                MessagesModelCapabilities {
                    supports_output_config: true,
                    ..MessagesModelCapabilities::default()
                },
                None,
            ),
            json!(["effort-2025-11-24"])
        );
    }

    #[rstest]
    #[case::display_updates(json!({"type": "adaptive", "display": "updates"}), json!(["thinking-display-updates-2026-08-18"]))]
    #[case::block_binding(json!({"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}), json!(["thinking-binding-controls-2026-08-01"]))]
    fn thinking_controls_add_their_betas(#[case] thinking: Value, #[case] expected: Value) {
        let capabilities = MessagesModelCapabilities {
            supports_reasoning: true,
            supports_adaptive_thinking: true,
            ..MessagesModelCapabilities::default()
        };
        assert_eq!(
            betas(json!({"thinking": thinking}), capabilities, None),
            expected
        );
    }

    #[rstest]
    #[case::model_with_per_turn_effort(true, json!({"effort": "high"}))]
    #[case::model_without_per_turn_effort(false, Value::Null)]
    fn mid_conversation_output_config_is_sent_only_to_a_model_with_per_turn_effort(
        #[case] supports_per_turn_effort: bool,
        #[case] sent_output_config: Value,
    ) {
        let (body, _) = sent(
            json!({"messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "system", "content": "Answer briefly", "output_config": {"effort": "high"}},
                {"role": "user", "content": [{"type": "text", "text": "Go on"}]},
            ]}),
            MessagesModelCapabilities {
                supports_mid_conversation_system: true,
                bedrock: BedrockCapabilities {
                    supports_per_turn_effort,
                    ..BedrockCapabilities::default()
                },
                ..MessagesModelCapabilities::default()
            },
            None,
            true,
        );
        assert_eq!(
            body["anthropic_beta"],
            json!(["mid-conversation-output-config-2026-07-01"])
        );
        assert_eq!(
            (
                &body["messages"][2]["output_config"],
                &body["messages"][2]["content"]
            ),
            (&sent_output_config, &json!("Answer briefly"))
        );
    }

    #[test]
    fn mid_conversation_tool_changes_add_their_beta() {
        let (body, _) = sent(
            json!({"messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
                {"role": "system", "content": [{"type": "tool_addition", "tool": {"type": "tool_reference", "tool_name": "x"}}]},
                {"role": "user", "content": "Go on"},
            ]}),
            MessagesModelCapabilities {
                supports_mid_conversation_system: true,
                ..MessagesModelCapabilities::default()
            },
            None,
            true,
        );
        assert_eq!(
            body["anthropic_beta"],
            json!(["mid-conversation-tool-changes-2026-07-01"])
        );
    }

    #[rstest]
    #[case::clear_at_stripped(
        json!({"role": "system", "content": "note", "clear_at": {"type": "turns"}}),
        true,
        json!([
            {"role": "user", "content": "a"},
            {"role": "system", "content": "note"},
            {"role": "user", "content": "b"}
        ])
    )]
    #[case::emptied_turn_dropped(
        json!({"role": "system", "content": "", "clear_at": {"type": "turns"}}),
        true,
        json!([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])
    )]
    #[case::kept_without_drop_params(
        json!({"role": "system", "content": "note", "clear_at": {"type": "turns"}}),
        false,
        json!([
            {"role": "user", "content": "a"},
            {"role": "system", "content": "note", "clear_at": {"type": "turns"}},
            {"role": "user", "content": "b"}
        ])
    )]
    fn a_system_field_the_body_betas_do_not_unlock_is_stripped_under_drop_params(
        #[case] system: Value,
        #[case] drop_params: bool,
        #[case] expected: Value,
    ) {
        let (body, _) = sent(
            json!({"messages": [{"role": "user", "content": "a"}, system, {"role": "user", "content": "b"}]}),
            MessagesModelCapabilities {
                supports_mid_conversation_system: true,
                ..MessagesModelCapabilities::default()
            },
            None,
            drop_params,
        );
        assert_eq!(body["messages"], expected);
    }
}
