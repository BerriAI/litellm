use litellm_auth::CredentialPlacement;
use litellm_host::interceptors::RetriedRequest;
use litellm_secret_value::SecretValue;

use litellm_env::resolve_non_empty;
use litellm_llms_types::{
    formats::messages::{
        ContentBlock, ContentBlockType, Message, MessageContent, MessagesOptionalParams,
        MessagesRequest, MessagesTool, ThinkingConfig,
    },
    providers::anthropic::MESSAGES_PATH,
    recognized::Recognized,
};
use litellm_router_types::LitellmParams;
use serde_json::Value;

use crate::anthropic::messages::handler::shape_anthropic_messages_request;
use crate::{
    Error,
    anthropic::{
        common_utils::{has_anthropic_credential, strip_billing_metadata_from_system},
        messages::transformation::{
            ANTHROPIC_MESSAGES_CONFIG, transform_messages_request,
            update_headers_with_anthropic_beta,
        },
    },
    base_llm::{
        auth::{AuthScheme, Headers, ValidatedEnvironment},
        messages::{
            context::{MessagesModelCapabilities, MessagesShapeOptions, MessagesTransformContext},
            tools::ToolCustomField,
            transformation::{MessagesAuth, MessagesDialect, MessagesEndpoint, MessagesReply},
        },
    },
};

pub const DEEPSEEK_API_KEY_ENV: &str = "DEEPSEEK_API_KEY";
pub const DEEPSEEK_ANTHROPIC_API_BASE_ENV: &str = "DEEPSEEK_ANTHROPIC_API_BASE";
pub const DEEPSEEK_API_BASE_ENV: &str = "DEEPSEEK_API_BASE";
pub const DEFAULT_DEEPSEEK_ANTHROPIC_API_BASE: &str = "https://api.deepseek.com/anthropic";

const ANTHROPIC_PATH_SEGMENT: &str = "/anthropic";
const CUSTOM_TOOL_TYPE: &str = "custom";
const ASSISTANT_ROLE: &str = "assistant";
const USER_ROLE: &str = "user";

/// DeepSeek's Anthropic-compatible Messages API: the Anthropic payload shaping, a key in
/// `x-api-key`, and a host that rejects the explicit `custom` tool discriminator and the
/// first-party billing system blocks, and that in thinking mode needs a thinking block on every
/// assistant turn of the open tool loop.
pub struct DeepSeekMessagesConfig;

pub const DEEPSEEK_MESSAGES_CONFIG: DeepSeekMessagesConfig = DeepSeekMessagesConfig;

impl MessagesEndpoint for DeepSeekMessagesConfig {
    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        _model: &str,
        _litellm_params: &LitellmParams,
        _stream: bool,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error> {
        Ok(complete_deepseek_anthropic_url(api_base, env_lookup))
    }
    fn checks_claude_signatures(
        &self,
        _api_base: Option<&str>,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        false
    }
}

impl MessagesAuth for DeepSeekMessagesConfig {
    fn secret_names(&self) -> &'static [&'static str] {
        &[
            DEEPSEEK_API_KEY_ENV,
            DEEPSEEK_ANTHROPIC_API_BASE_ENV,
            DEEPSEEK_API_BASE_ENV,
        ]
    }

    /// A forwarded `x-api-key` or `authorization` is the credential; otherwise the DeepSeek
    /// key goes in `x-api-key`.
    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        _model: &str,
        _optional_params: &MessagesOptionalParams,
        _litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        if has_anthropic_credential(&headers) {
            return Ok(ValidatedEnvironment {
                headers,
                auth: AuthScheme::Forwarded,
            });
        }
        let key = get_api_key(api_key, env_lookup).ok_or(Error::Auth(
            litellm_auth::Error::MissingApiKey {
                provider: "DeepSeek",
                environment_variable: DEEPSEEK_API_KEY_ENV,
            },
        ))?;
        Ok(ValidatedEnvironment {
            headers,
            auth: AuthScheme::Credential {
                placement: CredentialPlacement::Header("x-api-key"),
                secret: SecretValue::new(key),
            },
        })
    }
}

impl MessagesDialect for DeepSeekMessagesConfig {
    fn without_dropped_thinking(
        &self,
        request: MessagesRequest,
        context: &MessagesTransformContext,
    ) -> MessagesRequest {
        ANTHROPIC_MESSAGES_CONFIG.without_dropped_thinking(request, context)
    }

    fn dropping_mismatched_thinking(
        &self,
        request: MessagesRequest,
        capabilities: &MessagesModelCapabilities,
    ) -> MessagesRequest {
        ANTHROPIC_MESSAGES_CONFIG.dropping_mismatched_thinking(request, capabilities)
    }

    fn shape_request(
        &self,
        request: MessagesRequest,
        options: MessagesShapeOptions,
    ) -> Result<MessagesRequest, Error> {
        shape_anthropic_messages_request(request, options)
    }

    fn tool_custom_field(&self, _model: &str) -> ToolCustomField {
        ToolCustomField::Rewrite {
            hoist_defer_loading: false,
        }
    }

    fn transform_anthropic_messages_request(
        &self,
        request: MessagesRequest,
        context: &MessagesTransformContext,
    ) -> Result<MessagesRequest, Error> {
        let request = transform_messages_request(without_billing_system_blocks(request), context)?;
        Ok(with_open_tool_loop_thinking(
            without_custom_tool_type(request),
            &context.thinking.capabilities,
        ))
    }

    fn default_headers(&self) -> &'static [(&'static str, &'static str)] {
        ANTHROPIC_MESSAGES_CONFIG.default_headers()
    }

    fn request_headers(&self, headers: Headers, request: &MessagesRequest) -> Headers {
        update_headers_with_anthropic_beta(headers, request)
    }
}

impl MessagesReply for DeepSeekMessagesConfig {
    fn retry_after_http_error(
        &self,
        status: u16,
        error_text: &str,
        request_body: &Value,
        context: &MessagesTransformContext,
    ) -> Option<RetriedRequest> {
        ANTHROPIC_MESSAGES_CONFIG.retry_after_http_error(status, error_text, request_body, context)
    }
}

pub fn get_api_key(
    api_key: Option<&str>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> Option<String> {
    resolve_non_empty(api_key, env_lookup, &[DEEPSEEK_API_KEY_ENV])
}

pub fn get_api_base(api_base: Option<&str>, env_lookup: &dyn Fn(&str) -> Option<String>) -> String {
    resolve_non_empty(
        api_base,
        env_lookup,
        &[DEEPSEEK_ANTHROPIC_API_BASE_ENV, DEEPSEEK_API_BASE_ENV],
    )
    .unwrap_or_else(|| DEFAULT_DEEPSEEK_ANTHROPIC_API_BASE.to_string())
}

/// Python's `get_complete_url`: a base already ending in the Anthropic messages path is kept,
/// otherwise the OpenAI compatible suffixes are peeled off and `/anthropic/v1/messages` is
/// appended once.
pub fn complete_deepseek_anthropic_url(
    api_base: Option<&str>,
    env_lookup: &dyn Fn(&str) -> Option<String>,
) -> String {
    let api_base = get_api_base(api_base, env_lookup);
    let api_base = api_base.trim_end_matches('/');
    if api_base.ends_with(MESSAGES_PATH) && api_base.contains("/anthropic/") {
        return api_base.to_string();
    }
    let api_base = [MESSAGES_PATH, "/v1", "/beta"]
        .into_iter()
        .fold(api_base, |base, suffix| {
            base.strip_suffix(suffix).unwrap_or(base)
        });
    if api_base.ends_with(ANTHROPIC_PATH_SEGMENT) || api_base.contains("/anthropic/") {
        return format!("{api_base}{MESSAGES_PATH}");
    }
    format!("{api_base}{ANTHROPIC_PATH_SEGMENT}{MESSAGES_PATH}")
}

fn without_billing_system_blocks(request: MessagesRequest) -> MessagesRequest {
    MessagesRequest {
        params: MessagesOptionalParams {
            system: request
                .params
                .system
                .and_then(strip_billing_metadata_from_system),
            ..request.params
        },
        ..request
    }
}

fn without_custom_tool_type(request: MessagesRequest) -> MessagesRequest {
    MessagesRequest {
        params: MessagesOptionalParams {
            tools: request
                .params
                .tools
                .map(|tools| tools.into_iter().map(sanitize_tool).collect()),
            ..request.params
        },
        ..request
    }
}

/// DeepSeek rejects Anthropic's explicit `{"type": "custom"}` tool discriminator, so it is
/// dropped; every other tool is sent as given.
fn sanitize_tool(tool: Recognized<MessagesTool>) -> Recognized<MessagesTool> {
    match tool {
        Recognized::Unrecognized(Value::Object(fields))
            if fields.get("type").and_then(Value::as_str) == Some(CUSTOM_TOOL_TYPE) =>
        {
            Recognized::Unrecognized(Value::Object(
                fields
                    .into_iter()
                    .filter(|(name, _)| name != "type")
                    .collect(),
            ))
        }
        other => other,
    }
}

/// In thinking mode DeepSeek answers 400 unless every assistant turn after the last user turn that
/// is more than tool results carries a thinking block once a tool result follows it, so each such
/// turn without one gets an empty block first. Earlier turns and a prefill with no tool result
/// before it are sent as given, and nothing changes when the request will not think, meaning
/// thinking is disabled, or left unset on a model the model map lists without reasoning.
fn with_open_tool_loop_thinking(
    request: MessagesRequest,
    capabilities: &MessagesModelCapabilities,
) -> MessagesRequest {
    let thinks = match request.params.thinking {
        Some(Recognized::Known(ThinkingConfig::Disabled(_))) => false,
        Some(_) => true,
        None => !capabilities.known_non_reasoning,
    };
    if !thinks {
        return request;
    }
    let loop_start = request
        .messages
        .iter()
        .rposition(|message| !continues_tool_loop(message))
        .map_or(0, |last_real_turn| last_real_turn + 1);
    if !request.messages[loop_start..]
        .iter()
        .any(is_tool_result_turn)
    {
        return request;
    }
    MessagesRequest {
        messages: request
            .messages
            .into_iter()
            .enumerate()
            .map(|(index, message)| {
                if index < loop_start {
                    message
                } else {
                    with_thinking_block(message)
                }
            })
            .collect(),
        ..request
    }
}

fn continues_tool_loop(message: &Recognized<Message>) -> bool {
    match message {
        Recognized::Known(message) => message.role != USER_ROLE || only_tool_results(message),
        Recognized::Unrecognized(message) => {
            message.get("role").and_then(Value::as_str) != Some(USER_ROLE)
        }
    }
}

fn is_tool_result_turn(message: &Recognized<Message>) -> bool {
    matches!(
        message,
        Recognized::Known(message) if message.role == USER_ROLE && only_tool_results(message)
    )
}

fn only_tool_results(message: &Message) -> bool {
    let blocks = message.blocks();
    !blocks.is_empty()
        && blocks
            .iter()
            .all(|block| block.is_type(ContentBlockType::ToolResult))
}

fn with_thinking_block(message: Recognized<Message>) -> Recognized<Message> {
    match message {
        Recognized::Known(message)
            if message.role == ASSISTANT_ROLE
                && !message
                    .blocks()
                    .iter()
                    .any(|block| block.is_type(ContentBlockType::Thinking)) =>
        {
            let blocks = match message.content {
                MessageContent::Text(text) => vec![ContentBlock::text(text)],
                MessageContent::Blocks(blocks) => blocks,
            };
            Recognized::Known(Message {
                content: MessageContent::Blocks(
                    std::iter::once(empty_thinking_block())
                        .chain(blocks)
                        .collect(),
                ),
                ..message
            })
        }
        other => other,
    }
}

fn empty_thinking_block() -> ContentBlock {
    ContentBlock {
        block_type: Some(Recognized::Known(ContentBlockType::Thinking)),
        thinking: Some(String::new()),
        ..ContentBlock::default()
    }
}

#[cfg(test)]
mod tests {
    use litellm_auth::CredentialPlacement;
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn request_from(value: Value) -> MessagesRequest {
        serde_json::from_value(value).unwrap()
    }

    fn transformed(value: Value) -> Value {
        serde_json::to_value(
            DEEPSEEK_MESSAGES_CONFIG
                .transform_anthropic_messages_request(
                    request_from(value),
                    &MessagesTransformContext::default(),
                )
                .unwrap(),
        )
        .unwrap()
    }

    #[rstest]
    #[case::no_base(None)]
    #[case::anthropic_v1("https://api.deepseek.com/anthropic/v1")]
    #[case::anthropic("https://api.deepseek.com/anthropic")]
    #[case::anthropic_with_trailing_slash("https://api.deepseek.com/anthropic/")]
    #[case::host_only("https://api.deepseek.com")]
    #[case::openai_v1("https://api.deepseek.com/v1")]
    #[case::openai_messages("https://api.deepseek.com/v1/messages")]
    #[case::openai_beta("https://api.deepseek.com/beta")]
    #[case::complete("https://api.deepseek.com/anthropic/v1/messages")]
    fn every_base_spelling_reaches_the_anthropic_messages_endpoint(
        #[case] api_base: impl Into<Option<&'static str>>,
    ) {
        assert_eq!(
            complete_deepseek_anthropic_url(api_base.into(), &no_env),
            "https://api.deepseek.com/anthropic/v1/messages"
        );
    }

    #[rstest]
    #[case::proxy_under_anthropic_prefix(
        "https://proxy.example/anthropic/v1/messages",
        "https://proxy.example/anthropic/v1/messages"
    )]
    #[case::messages_path_without_the_anthropic_segment_is_rebuilt(
        "https://proxy.example/v1/messages",
        "https://proxy.example/anthropic/v1/messages"
    )]
    #[case::anthropic_segment_in_the_middle_is_kept(
        "https://proxy.example/anthropic/tenant",
        "https://proxy.example/anthropic/tenant/v1/messages"
    )]
    fn custom_bases_follow_the_python_url_rules(#[case] api_base: &str, #[case] expected: &str) {
        assert_eq!(
            complete_deepseek_anthropic_url(Some(api_base), &no_env),
            expected
        );
    }

    #[rstest]
    #[case::anthropic_base_wins(
        &[("DEEPSEEK_ANTHROPIC_API_BASE", "https://anthropic.example"), ("DEEPSEEK_API_BASE", "https://openai.example/v1")],
        "https://anthropic.example/anthropic/v1/messages"
    )]
    #[case::openai_base_is_the_fallback(
        &[("DEEPSEEK_API_BASE", "https://openai.example/v1")],
        "https://openai.example/anthropic/v1/messages"
    )]
    #[case::blank_env_is_absent(
        &[("DEEPSEEK_ANTHROPIC_API_BASE", " "), ("DEEPSEEK_API_BASE", "")],
        "https://api.deepseek.com/anthropic/v1/messages"
    )]
    fn the_base_comes_from_the_environment_in_python_order(
        #[case] env: &[(&str, &str)],
        #[case] expected: &str,
    ) {
        let lookup = |name: &str| {
            env.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        };
        assert_eq!(complete_deepseek_anthropic_url(None, &lookup), expected);
    }

    fn validated(
        forwarded: &[(&str, &str)],
        api_key: Option<&str>,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        DEEPSEEK_MESSAGES_CONFIG.validate_environment(
            forwarded
                .iter()
                .map(|(name, value)| (name.to_string(), value.to_string()))
                .collect(),
            api_key,
            "deepseek-v4-pro",
            &MessagesOptionalParams::default(),
            &LitellmParams::default(),
            env,
        )
    }

    #[rstest]
    #[case::param(Some("sk-deepseek"), &[], "sk-deepseek")]
    #[case::env(None, &[("DEEPSEEK_API_KEY", "sk-env")], "sk-env")]
    #[case::blank_param_falls_back_to_env(Some(" "), &[("DEEPSEEK_API_KEY", "sk-env")], "sk-env")]
    fn the_deepseek_key_goes_in_x_api_key(
        #[case] api_key: Option<&str>,
        #[case] env: &[(&str, &str)],
        #[case] expected: &str,
    ) {
        let lookup = |name: &str| {
            env.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        };
        let validated = validated(&[], api_key, &lookup).unwrap();
        assert!(matches!(
            validated.auth,
            AuthScheme::Credential {
                placement: CredentialPlacement::Header("x-api-key"),
                ref secret
            } if secret.expose() == expected
        ));
        assert!(validated.headers.is_empty());
    }

    #[rstest]
    #[case::x_api_key(&[("X-Api-Key", "caller")])]
    #[case::bearer(&[("Authorization", "Bearer caller")])]
    fn a_forwarded_credential_is_sent_as_is(#[case] forwarded: &[(&str, &str)]) {
        assert!(matches!(
            validated(forwarded, Some("sk-deepseek"), &no_env)
                .unwrap()
                .auth,
            AuthScheme::Forwarded
        ));
    }

    #[rstest]
    fn a_call_without_a_key_names_the_deepseek_variable() {
        assert!(matches!(
            validated(&[], None, &no_env).unwrap_err(),
            Error::Auth(litellm_auth::Error::MissingApiKey {
                provider: "DeepSeek",
                environment_variable: "DEEPSEEK_API_KEY",
            })
        ));
    }

    #[rstest]
    fn secret_names_cover_the_key_and_both_bases() {
        assert_eq!(
            DEEPSEEK_MESSAGES_CONFIG.secret_names(),
            &[
                "DEEPSEEK_API_KEY",
                "DEEPSEEK_ANTHROPIC_API_BASE",
                "DEEPSEEK_API_BASE"
            ]
        );
    }

    #[rstest]
    fn default_headers_are_anthropic_version_and_json() {
        assert_eq!(
            DEEPSEEK_MESSAGES_CONFIG.default_headers(),
            &[
                ("anthropic-version", "2023-06-01"),
                ("content-type", "application/json"),
            ]
        );
    }

    #[rstest]
    fn the_custom_discriminator_is_dropped_and_other_tools_are_kept() {
        let body = transformed(json!({
            "model": "deepseek-v4-pro",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "Use the tool."}],
            "tools": [
                {"type": "custom", "name": "get_weather", "description": "Get weather", "input_schema": {"type": "object"}},
                {"name": "untyped", "input_schema": {"type": "object"}},
                {"type": "web_search_20260209", "name": "web_search", "max_uses": 1},
                {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
            ]
        }));
        assert_eq!(
            body["tools"],
            json!([
                {"name": "get_weather", "description": "Get weather", "input_schema": {"type": "object"}},
                {"name": "untyped", "input_schema": {"type": "object"}},
                {"type": "web_search_20260209", "name": "web_search", "max_uses": 1},
                {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
            ])
        );
    }

    #[rstest]
    #[case::billing_block_among_others(
        json!([
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=1"},
            {"type": "text", "text": "real system prompt"}
        ]),
        Some(json!([{"type": "text", "text": "real system prompt"}]))
    )]
    #[case::only_billing_blocks(
        json!([{"type": "text", "text": "x-anthropic-billing-header: cc_version=1"}]),
        None
    )]
    #[case::billing_string(json!("x-anthropic-billing-header: cc_version=1"), None)]
    #[case::ordinary_string(json!("be terse"), Some(json!("be terse")))]
    #[case::empty_string(json!(""), None)]
    #[case::billing_text_in_a_non_text_block_is_kept(
        json!([{"type": "other", "text": "x-anthropic-billing-header: cc_version=1"}]),
        Some(json!([{"type": "other", "text": "x-anthropic-billing-header: cc_version=1"}]))
    )]
    fn billing_metadata_is_stripped_from_the_system_prompt(
        #[case] system: Value,
        #[case] expected: Option<Value>,
    ) {
        let body = transformed(json!({
            "model": "deepseek-v4-pro",
            "max_tokens": 100,
            "system": system,
            "messages": [{"role": "user", "content": "hi"}]
        }));
        assert_eq!(body.get("system").cloned(), expected);
    }

    #[rstest]
    #[case::signed("sig")]
    #[case::unsigned("")]
    fn thinking_history_and_params_pass_through(#[case] signature: &str) {
        let messages = json!([
            {"role": "user", "content": "Use the tool."},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "I should call the tool.", "signature": signature},
                {"type": "tool_use", "id": "toolu_123", "name": "get_weather", "input": {"city": "Sao Paulo"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_123", "content": "Sunny"}]}
        ]);
        let body = transformed(json!({
            "model": "deepseek-v4-pro",
            "max_tokens": 100,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": messages
        }));
        assert_eq!(body["messages"], messages);
        assert_eq!(
            body["thinking"],
            json!({"type": "enabled", "budget_tokens": 1024})
        );
    }

    #[rstest]
    #[case::without_client_betas(&[])]
    #[case::with_client_betas(&[("anthropic-beta", "claude-code-20250219,interleaved-thinking-2025-05-14")])]
    fn safeguards_and_client_betas_reach_deepseek_as_sent(#[case] client: &[(&str, &str)]) {
        let safeguards = json!([{"type": "dangerous_tool_use", "classifier_context": {"v": 1}}]);
        let body = json!({
            "model": "deepseek-v4-pro",
            "max_tokens": 100,
            "messages": [{"role": "user", "content": "hi"}],
            "safeguards": safeguards
        });
        let headers: Headers = client
            .iter()
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect();
        assert_eq!(
            DEEPSEEK_MESSAGES_CONFIG.request_headers(headers.clone(), &request_from(body.clone())),
            headers
        );
        assert_eq!(transformed(body)["safeguards"], safeguards);
    }

    fn question() -> Value {
        json!({"role": "user", "content": "What is the weather in Paris?"})
    }

    fn follow_up() -> Value {
        json!({"role": "user", "content": "And in Berlin?"})
    }

    fn assistant(content: Value) -> Value {
        json!({"role": "assistant", "content": content})
    }

    fn tool_use(id: &str) -> Value {
        json!({"type": "tool_use", "id": id, "name": "get_weather", "input": {"city": "Paris"}})
    }

    fn tool_result(id: &str) -> Value {
        json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": id, "content": "sunny"}]})
    }

    fn empty_thinking() -> Value {
        json!({"type": "thinking", "thinking": ""})
    }

    fn outbound_messages(messages: Value, thinking: Option<Value>) -> Value {
        transformed(json!({
            "model": "deepseek-v4-pro",
            "max_tokens": 100,
            "thinking": thinking,
            "messages": messages
        }))["messages"]
            .clone()
    }

    #[rstest]
    #[case::open_loop_tool_use_turn(
        json!([question(), assistant(json!([tool_use("toolu_1")])), tool_result("toolu_1")]),
        json!([question(), assistant(json!([empty_thinking(), tool_use("toolu_1")])), tool_result("toolu_1")])
    )]
    #[case::every_turn_of_the_open_loop(
        json!([
            question(),
            assistant(json!([tool_use("toolu_1")])),
            tool_result("toolu_1"),
            assistant(json!([tool_use("toolu_2")])),
            tool_result("toolu_2")
        ]),
        json!([
            question(),
            assistant(json!([empty_thinking(), tool_use("toolu_1")])),
            tool_result("toolu_1"),
            assistant(json!([empty_thinking(), tool_use("toolu_2")])),
            tool_result("toolu_2")
        ])
    )]
    #[case::only_the_loop_after_the_last_user_text_turn(
        json!([
            question(),
            assistant(json!([tool_use("toolu_1")])),
            tool_result("toolu_1"),
            assistant(json!("Paris is sunny.")),
            follow_up(),
            assistant(json!([tool_use("toolu_2")])),
            tool_result("toolu_2")
        ]),
        json!([
            question(),
            assistant(json!([tool_use("toolu_1")])),
            tool_result("toolu_1"),
            assistant(json!("Paris is sunny.")),
            follow_up(),
            assistant(json!([empty_thinking(), tool_use("toolu_2")])),
            tool_result("toolu_2")
        ])
    )]
    #[case::string_prefill(
        json!([question(), assistant(json!([tool_use("toolu_1")])), tool_result("toolu_1"), assistant(json!("It"))]),
        json!([
            question(),
            assistant(json!([empty_thinking(), tool_use("toolu_1")])),
            tool_result("toolu_1"),
            assistant(json!([empty_thinking(), {"type": "text", "text": "It"}]))
        ])
    )]
    #[case::list_prefill(
        json!([
            question(),
            assistant(json!([tool_use("toolu_1")])),
            tool_result("toolu_1"),
            assistant(json!([{"type": "text", "text": "It"}]))
        ]),
        json!([
            question(),
            assistant(json!([empty_thinking(), tool_use("toolu_1")])),
            tool_result("toolu_1"),
            assistant(json!([empty_thinking(), {"type": "text", "text": "It"}]))
        ])
    )]
    #[case::prefill_without_content_is_sent_as_given(
        json!([question(), assistant(json!([tool_use("toolu_1")])), tool_result("toolu_1"), assistant(Value::Null)]),
        json!([
            question(),
            assistant(json!([empty_thinking(), tool_use("toolu_1")])),
            tool_result("toolu_1"),
            assistant(Value::Null)
        ])
    )]
    #[case::tool_result_with_text_closes_the_loop(
        json!([
            question(),
            assistant(json!([tool_use("toolu_1")])),
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"},
                {"type": "text", "text": "Go on."}
            ]}
        ]),
        json!([
            question(),
            assistant(json!([tool_use("toolu_1")])),
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"},
                {"type": "text", "text": "Go on."}
            ]}
        ])
    )]
    #[case::plain_conversation(
        json!([question(), assistant(json!("Paris is sunny.")), follow_up()]),
        json!([question(), assistant(json!("Paris is sunny.")), follow_up()])
    )]
    #[case::prefill_without_a_tool_result(
        json!([question(), assistant(json!("{\"color\": \""))]),
        json!([question(), assistant(json!("{\"color\": \""))])
    )]
    #[case::system_turn_after_the_tool_result(
        json!([
            question(),
            assistant(json!([tool_use("toolu_1")])),
            tool_result("toolu_1"),
            {"role": "system", "content": "<total_tokens>1000 tokens left</total_tokens>"}
        ]),
        json!([
            question(),
            assistant(json!([empty_thinking(), tool_use("toolu_1")])),
            tool_result("toolu_1"),
            {"role": "system", "content": "<total_tokens>1000 tokens left</total_tokens>"}
        ])
    )]
    fn open_tool_loop_turns_get_an_empty_thinking_block(
        #[case] messages: Value,
        #[case] expected: Value,
    ) {
        assert_eq!(outbound_messages(messages, None), expected);
    }

    #[rstest]
    #[case::disabled(json!({"type": "disabled"}), json!([tool_use("toolu_1")]))]
    #[case::enabled(
        json!({"type": "enabled", "budget_tokens": 1024}),
        json!([empty_thinking(), tool_use("toolu_1")])
    )]
    #[case::adaptive(json!({"type": "adaptive"}), json!([empty_thinking(), tool_use("toolu_1")]))]
    fn disabled_thinking_leaves_the_open_tool_loop_as_sent(
        #[case] thinking: Value,
        #[case] expected_content: Value,
    ) {
        let messages = outbound_messages(
            json!([
                question(),
                assistant(json!([tool_use("toolu_1")])),
                tool_result("toolu_1")
            ]),
            Some(thinking),
        );
        assert_eq!(messages[1]["content"], expected_content);
    }

    #[rstest]
    #[case::thinking_unset(None, false)]
    #[case::thinking_enabled(Some(json!({"type": "enabled", "budget_tokens": 1024})), true)]
    fn a_model_listed_without_reasoning_gets_the_block_only_when_the_request_thinks(
        #[case] thinking: Option<Value>,
        #[case] gets_block: bool,
    ) {
        let context = MessagesTransformContext::new(
            MessagesModelCapabilities {
                known_non_reasoning: true,
                ..MessagesModelCapabilities::default()
            },
            false,
        );
        let sent = DEEPSEEK_MESSAGES_CONFIG
            .transform_anthropic_messages_request(
                request_from(json!({
                    "model": "deepseek-chat",
                    "max_tokens": 100,
                    "thinking": thinking,
                    "messages": [
                        question(),
                        assistant(json!([tool_use("toolu_1")])),
                        tool_result("toolu_1")
                    ]
                })),
                &context,
            )
            .unwrap();
        assert_eq!(
            serde_json::to_value(sent).unwrap()["messages"][1]["content"][0] == empty_thinking(),
            gets_block
        );
    }

    #[rstest]
    #[case::output_config(json!({"output_config": {"effort": "none"}}))]
    #[case::reasoning_effort(json!({"reasoning_effort": "none"}))]
    fn effort_none_adds_the_block_only_while_the_sent_request_still_thinks(#[case] params: Value) {
        let messages = json!([
            question(),
            assistant(json!([tool_use("toolu_1")])),
            tool_result("toolu_1")
        ]);
        let body =
            json!({"model": "deepseek-v4-pro", "max_tokens": 100, "messages": messages.clone()})
                .as_object()
                .into_iter()
                .chain(params.as_object())
                .flatten()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect::<serde_json::Map<_, _>>();
        let sent = transformed(Value::Object(body));
        let still_thinks = sent["thinking"]["type"] != "disabled";
        assert_eq!(
            sent["messages"][1]["content"][0] == empty_thinking(),
            still_thinks
        );
    }
}
