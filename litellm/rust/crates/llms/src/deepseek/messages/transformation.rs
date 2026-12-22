use litellm_auth::CredentialPlacement;
use litellm_host::interceptors::RetriedRequest;
use litellm_secret_value::SecretValue;

use litellm_env::resolve_non_empty;
use litellm_llms_types::{
    formats::messages::{
        ContentBlock, ContentBlockType, EffortLevel, Message, MessageContent,
        MessagesOptionalParams, MessagesRequest, MessagesTool, OutputConfig,
    },
    providers::anthropic::MESSAGES_PATH,
    recognized::Recognized,
};
use litellm_python_compat::{json::from_json, repr::repr};
use litellm_router_types::LitellmParams;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::anthropic::messages::handler::shape_anthropic_messages_request;
use crate::{
    Error, ErrorDetail,
    anthropic::{
        beta_headers::BetaPolicy,
        common_utils::{has_anthropic_credential, strip_billing_metadata_from_system},
        messages::transformation::{ANTHROPIC_MESSAGES_CONFIG, transform_messages_request},
    },
    base_llm::{
        auth::{AuthScheme, Headers, ValidatedEnvironment},
        messages::{
            context::{
                MessagesModelCapabilities, MessagesShapeOptions, MessagesTransformContext,
                ThinkingContext,
            },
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
const NO_EFFORT: &str = "none";
/// Python's `DEEPSEEK_EFFORT_LEVELS`, in the order its error lists them.
const EFFORT_LEVELS: [&str; 8] = [
    NO_EFFORT, "minimal", "low", "medium", "high", "xhigh", "ultra", "max",
];

/// DeepSeek's Anthropic-compatible Messages API: the Anthropic payload shaping, a key in
/// `x-api-key`, native effort levels, and a host that rejects the explicit `custom` tool discriminator and the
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
    fn reads_module_api_key(&self) -> bool {
        true
    }

    fn secret_names(&self) -> &'static [&'static str] {
        &[
            DEEPSEEK_API_KEY_ENV,
            DEEPSEEK_ANTHROPIC_API_BASE_ENV,
            DEEPSEEK_API_BASE_ENV,
        ]
    }

    /// A forwarded `x-api-key` or `authorization` is the credential; otherwise the DeepSeek
    /// key goes in `x-api-key`. Without either the call goes out unauthenticated, as in Python,
    /// so a proxy that needs no key can stand in for DeepSeek.
    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        _model: &str,
        _optional_params: &MessagesOptionalParams,
        _litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let key = get_api_key(api_key, env_lookup).filter(|_| !has_anthropic_credential(&headers));
        Ok(ValidatedEnvironment {
            headers,
            auth: key.map_or(AuthScheme::Forwarded, |key| AuthScheme::Credential {
                placement: CredentialPlacement::Header("x-api-key"),
                secret: SecretValue::new(key),
            }),
        })
    }

    fn skips_module_api_key(
        &self,
        _litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        get_api_key(None, env_lookup).is_some()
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
        let capabilities = &context.thinking.capabilities;
        let takes_effort_as_sent = !capabilities.known_non_reasoning;
        let request = if takes_effort_as_sent {
            with_deepseek_effort(request, context.drops_unsupported_params)?
        } else {
            request
        };
        let context = MessagesTransformContext {
            thinking: ThinkingContext {
                takes_effort_as_sent,
                ..context.thinking
            },
            ..*context
        };
        let request = transform_messages_request(without_billing_system_blocks(request), &context)?;
        Ok(with_open_tool_loop_thinking(
            without_custom_tool_type(request),
            &context.thinking.capabilities,
        ))
    }

    fn default_headers(&self) -> &'static [(&'static str, &'static str)] {
        ANTHROPIC_MESSAGES_CONFIG.default_headers()
    }

    /// Python filters every beta out, since its beta config lists none for DeepSeek.
    fn request_headers(&self, headers: Headers, _request: &MessagesRequest) -> Headers {
        BetaPolicy::Drop.apply(headers)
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

/// Python's `_deepseek_effort_params`: DeepSeek reads its own levels in `output_config.effort`, so
/// `reasoning_effort` moves there when the caller set no level itself, and a level DeepSeek does
/// not have is refused, or dropped under `drop_params`.
fn with_deepseek_effort(
    request: MessagesRequest,
    drop_params: bool,
) -> Result<MessagesRequest, Error> {
    let alias = match as_sent(request.params.reasoning_effort.as_ref()) {
        Some(Value::String(alias)) => alias,
        _ => return with_output_config_effort(request, None, drop_params),
    };
    let request = MessagesRequest {
        params: MessagesOptionalParams {
            reasoning_effort: None,
            ..request.params
        },
        ..request
    };
    match (is_effort_level(&alias), drop_params) {
        (true, _) => with_output_config_effort(request, Some(alias), drop_params),
        (false, true) => with_output_config_effort(request, None, drop_params),
        (false, false) => Err(invalid_effort("reasoning_effort", &Value::String(alias))),
    }
}

fn with_output_config_effort(
    request: MessagesRequest,
    alias: Option<String>,
    drop_params: bool,
) -> Result<MessagesRequest, Error> {
    let config = match request.params.output_config.clone() {
        Some(Recognized::Known(config)) => config,
        None | Some(Recognized::Unrecognized(Value::Null)) => OutputConfig::default(),
        Some(Recognized::Unrecognized(_)) => return Ok(request),
    };
    let requested = as_sent(config.effort.as_ref()).filter(|effort| !effort.is_null());
    if requested.is_none() && alias.is_none() {
        return Ok(request);
    }
    if requested
        .as_ref()
        .and_then(Value::as_str)
        .is_some_and(is_effort_level)
    {
        return Ok(request);
    }
    if let Some(requested) = requested.filter(|_| !drop_params) {
        return Err(invalid_effort("output_config.effort", &requested));
    }
    let thinking = request
        .params
        .thinking
        .filter(|_| alias.as_deref() != Some(NO_EFFORT));
    let config = OutputConfig {
        effort: alias.map(effort_level),
        ..config
    };
    Ok(MessagesRequest {
        params: MessagesOptionalParams {
            thinking,
            output_config: (config != OutputConfig::default()).then_some(Recognized::Known(config)),
            ..request.params
        },
        ..request
    })
}

fn is_effort_level(effort: &str) -> bool {
    EFFORT_LEVELS.contains(&effort)
}

/// A level as `output_config.effort` holds it: the ones Anthropic has are typed, the ones only
/// DeepSeek has are kept as written.
fn effort_level(level: String) -> Recognized<EffortLevel> {
    let level = Value::String(level);
    EffortLevel::deserialize(&level).map_or(Recognized::Unrecognized(level), Recognized::Known)
}

/// The JSON the caller sent for a field that was read into its type.
fn as_sent<T: Serialize>(field: Option<&T>) -> Option<Value> {
    field.and_then(|field| serde_json::to_value(field).ok())
}

fn invalid_effort(field: &'static str, effort: &Value) -> Error {
    Error::InvalidRequest(ErrorDetail::InvalidDeepSeekEffort {
        field,
        actual: repr(&from_json(effort.clone())),
        levels: EFFORT_LEVELS.map(|level| format!("'{level}'")).join(", "),
    })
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
/// thinking is disabled, or left unset with effort `none` or on a model the model map lists without
/// reasoning.
fn with_open_tool_loop_thinking(
    request: MessagesRequest,
    capabilities: &MessagesModelCapabilities,
) -> MessagesRequest {
    let thinking_type = as_sent(request.params.thinking.as_ref())
        .and_then(|thinking| thinking.get("type").cloned())
        .filter(|thinking_type| !thinking_type.is_null());
    let effort = as_sent(request.params.output_config.as_ref())
        .and_then(|config| config.get("effort").cloned());
    let thinks = match thinking_type {
        Some(thinking_type) => thinking_type != "disabled",
        None => {
            !capabilities.known_non_reasoning && effort.is_none_or(|effort| effort != NO_EFFORT)
        }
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
    fn a_call_without_a_key_is_sent_unauthenticated() {
        let validated = validated(&[], None, &no_env).unwrap();
        assert!(matches!(validated.auth, AuthScheme::Forwarded));
        assert!(validated.headers.is_empty());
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
    fn safeguards_reach_deepseek_as_sent_and_client_betas_do_not(#[case] client: &[(&str, &str)]) {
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
            DEEPSEEK_MESSAGES_CONFIG.request_headers(headers, &request_from(body.clone())),
            Headers::new()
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

    fn with_effort(
        fields: Value,
        capabilities: MessagesModelCapabilities,
        drop_params: bool,
    ) -> Result<Value, String> {
        let body =
            json!({"max_tokens": 4096, "messages": [question()], "model": "deepseek-v4-pro"})
                .as_object()
                .into_iter()
                .chain(fields.as_object())
                .flatten()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect();
        let context = MessagesTransformContext {
            drops_unsupported_params: drop_params,
            ..MessagesTransformContext::new(capabilities, drop_params)
        };
        let sent = DEEPSEEK_MESSAGES_CONFIG
            .transform_anthropic_messages_request(request_from(Value::Object(body)), &context)
            .map_err(|error| litellm_error::Report::new(&error).to_string())?;
        let sent = serde_json::to_value(sent).unwrap();
        Ok([
            "thinking",
            "output_config",
            "reasoning_effort",
            "temperature",
        ]
        .into_iter()
        .filter_map(|name| Some((name.to_owned(), sent.get(name)?.clone())))
        .collect::<serde_json::Map<_, _>>()
        .into())
    }

    #[rstest]
    #[case::anthropic_level(json!({"output_config": {"effort": "xhigh"}}), json!({"output_config": {"effort": "xhigh"}}))]
    #[case::deepseek_level(json!({"output_config": {"effort": "ultra"}}), json!({"output_config": {"effort": "ultra"}}))]
    #[case::alias(json!({"reasoning_effort": "minimal"}), json!({"output_config": {"effort": "minimal"}}))]
    #[case::the_callers_level_outranks_the_alias(
        json!({"reasoning_effort": "low", "output_config": {"effort": "max"}}),
        json!({"output_config": {"effort": "max"}})
    )]
    #[case::alias_beside_a_format(
        json!({"reasoning_effort": "low", "output_config": {"format": {"type": "json_schema"}}}),
        json!({"output_config": {"effort": "low", "format": {"type": "json_schema"}}})
    )]
    #[case::alias_none_clears_thinking(
        json!({"reasoning_effort": "none", "thinking": {"type": "enabled", "budget_tokens": 2048}}),
        json!({"output_config": {"effort": "none"}})
    )]
    #[case::the_callers_none_keeps_thinking(
        json!({"output_config": {"effort": "none"}, "thinking": {"type": "adaptive"}}),
        json!({"output_config": {"effort": "none"}, "thinking": {"type": "adaptive"}})
    )]
    #[case::temperature_beside_thinking(
        json!({"thinking": {"type": "adaptive"}, "temperature": 0.5}),
        json!({"thinking": {"type": "adaptive"}, "temperature": 0.5})
    )]
    fn a_reasoning_model_gets_deepseeks_own_effort_levels(
        #[case] fields: Value,
        #[case] expected: Value,
        #[values(false, true)] drop_params: bool,
    ) {
        assert_eq!(
            with_effort(fields, MessagesModelCapabilities::default(), drop_params),
            Ok(expected)
        );
    }

    #[rstest]
    #[case::alias(
        json!({"reasoning_effort": "extreme"}),
        "Invalid reasoning_effort: 'extreme'. DeepSeek accepts one of: 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'ultra', 'max'",
        json!({})
    )]
    #[case::output_config(
        json!({"output_config": {"effort": 5}}),
        "Invalid output_config.effort: 5. DeepSeek accepts one of: 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'ultra', 'max'",
        json!({})
    )]
    #[case::the_alias_replaces_it_when_dropped(
        json!({"output_config": {"effort": "extreme"}, "reasoning_effort": "high"}),
        "Invalid output_config.effort: 'extreme'. DeepSeek accepts one of: 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'ultra', 'max'",
        json!({"output_config": {"effort": "high"}})
    )]
    fn a_level_deepseek_does_not_have_is_refused_or_dropped(
        #[case] fields: Value,
        #[case] refused: &str,
        #[case] dropped: Value,
    ) {
        let capabilities = MessagesModelCapabilities::default();
        let error = with_effort(fields.clone(), capabilities, false).unwrap_err();
        assert!(error.contains(refused), "{error}");
        assert_eq!(with_effort(fields, capabilities, true), Ok(dropped));
    }

    #[rstest]
    fn a_model_listed_without_reasoning_keeps_anthropics_translation() {
        let capabilities = MessagesModelCapabilities {
            known_non_reasoning: true,
            ..MessagesModelCapabilities::default()
        };
        assert_eq!(
            with_effort(
                json!({"thinking": {"type": "adaptive"}}),
                capabilities,
                false
            ),
            Ok(json!({}))
        );
    }

    #[rstest]
    #[case::output_config(json!({"output_config": {"effort": "none"}}))]
    #[case::reasoning_effort(json!({"reasoning_effort": "none"}))]
    fn effort_none_adds_no_block_to_the_open_tool_loop(#[case] params: Value) {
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
        assert_eq!(sent["messages"], messages);
    }
}
