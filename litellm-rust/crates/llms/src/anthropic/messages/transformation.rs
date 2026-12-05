use litellm_auth::CredentialPlacement;
use litellm_http::request::header_value;
use litellm_llms_types::{
    formats::messages::{
        ContextEdit, ContextManagement, Message, MessagesOptionalParams, MessagesRequest, Speed,
    },
    providers::anthropic::{
        API_VERSION, AnthropicBeta, BetaProvider, BetaSet, DEFAULT_HEADERS, VERSION_HEADER,
    },
    recognized::Recognized,
};
use litellm_router_types::LitellmParams;
use serde_json::{Map, Value, json};

use super::{
    handler::{shape_anthropic_messages_request_keeping_tool_use_ids, with_sanitized_tool_use_ids},
    thinking::translate_thinking,
};
use crate::base_llm::messages::context::MessagesTransformContext;
use crate::{
    Error,
    anthropic::common_utils::{
        ANTHROPIC_API_BASE_ENV, ANTHROPIC_API_KEY_ENV, ANTHROPIC_AUTH_TOKEN_ENV,
        ANTHROPIC_BASE_URL_ENV, OauthHandling, complete_anthropic_url,
        drop_unpaired_advisor_blocks, get_auth_header, has_advisor_tool, has_anthropic_credential,
        is_anthropic_tool_use_id_pattern_error, is_tool_search_used, merge_beta_headers,
        messages_with_renamed_tool_use_ids, optionally_handle_anthropic_oauth,
        requires_native_compaction_beta, strip_advisor_blocks, strip_encrypted_reasoning_blocks,
        strip_unsigned_thinking_blocks,
    },
    base_llm::{
        auth::AuthScheme,
        messages::transformation::{BaseMessagesConfig, Headers, ValidatedEnvironment},
    },
};

const FIRST_VERSION_WITHOUT_SAMPLING_PARAMS: &str = "2026-10-21";
const ANTHROPIC_API_HOST: &str = "api.anthropic.com";
const UNSIGNED_THINKING_HOST_SUFFIXES: [&str; 6] = [
    "deepseek.com",
    "minimax.io",
    "minimaxi.com",
    "tencentcloudmaas.com",
    "z.ai",
    "bigmodel.cn",
];
const FOUNDRY_HOST_SUFFIXES: [&str; 3] = [
    "services.ai.azure.com",
    "openai.azure.com",
    "cognitiveservices.azure.com",
];

pub struct AnthropicMessagesConfig;

pub const ANTHROPIC_MESSAGES_CONFIG: AnthropicMessagesConfig = AnthropicMessagesConfig;

impl BaseMessagesConfig for AnthropicMessagesConfig {
    fn shape_request(
        &self,
        request: MessagesRequest,
        reasoning_auto_summary: bool,
    ) -> Result<MessagesRequest, Error> {
        shape_anthropic_messages_request_keeping_tool_use_ids(request, reasoning_auto_summary)
    }

    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        _model: &str,
        _litellm_params: &LitellmParams,
        _stream: bool,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error> {
        Ok(complete_anthropic_url(api_base, env_lookup))
    }

    fn checks_claude_signatures(
        &self,
        api_base: Option<&str>,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        !url::Url::parse(&complete_anthropic_url(api_base, env_lookup))
            .is_ok_and(|url| url.host_str().is_some_and(replays_unsigned_thinking))
    }

    fn transform_anthropic_messages_request(
        &self,
        request: MessagesRequest,
        context: &MessagesTransformContext,
    ) -> Result<MessagesRequest, Error> {
        transform_messages_request(request, context)
    }

    fn secret_names(&self) -> &'static [&'static str] {
        &[
            ANTHROPIC_API_KEY_ENV,
            ANTHROPIC_AUTH_TOKEN_ENV,
            ANTHROPIC_API_BASE_ENV,
            ANTHROPIC_BASE_URL_ENV,
        ]
    }

    /// Python's `validate_anthropic_messages_environment` up to the beta merge, which
    /// `request_headers` does once the request is final.
    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        _model: &str,
        _litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let headers = match optionally_handle_anthropic_oauth(headers, api_key) {
            OauthHandling::Bearer { headers, token } => {
                return Ok(ValidatedEnvironment {
                    headers,
                    auth: AuthScheme::Credential {
                        placement: CredentialPlacement::Bearer,
                        secret: token,
                    },
                });
            }
            OauthHandling::Untouched(headers) => headers,
        };
        if has_anthropic_credential(&headers) {
            return Ok(ValidatedEnvironment {
                headers,
                auth: AuthScheme::Forwarded,
            });
        }
        let auth = get_auth_header(api_key, env_lookup).ok_or(Error::Auth(
            litellm_auth::Error::MissingApiKey {
                provider: "Anthropic",
                environment_variable: ANTHROPIC_API_KEY_ENV,
            },
        ))?;
        Ok(ValidatedEnvironment { headers, auth })
    }

    fn default_headers(&self) -> &'static [(&'static str, &'static str)] {
        DEFAULT_HEADERS
    }

    fn request_headers(&self, headers: Headers, request: &MessagesRequest) -> Headers {
        merge_beta_headers(
            headers,
            provider_feature_betas(request, BetaProvider::Anthropic),
        )
    }

    fn request_body(
        &self,
        request: MessagesRequest,
        url: &str,
        headers: &Headers,
        drop_params: bool,
    ) -> Result<MessagesRequest, Error> {
        if serves_anthropic_api_versions(url) {
            return drop_sampling_params_removed_by_requested_version(
                with_sanitized_tool_use_ids(request),
                headers,
                drop_params,
            );
        }
        Ok(request)
    }

    fn retry_after_http_error(
        &self,
        status: u16,
        error_text: &str,
        request_body: &Value,
    ) -> Option<Value> {
        if status != 400 || !is_anthropic_tool_use_id_pattern_error(error_text) {
            return None;
        }
        let messages = messages_with_renamed_tool_use_ids(request_body)?;
        let mut fields = request_body.as_object()?.clone();
        fields.insert("messages".to_owned(), Value::Array(messages));
        Some(Value::Object(fields))
    }
}

pub(crate) fn transform_messages_request(
    request: MessagesRequest,
    context: &MessagesTransformContext,
) -> Result<MessagesRequest, Error> {
    if request.params.max_tokens.is_none() {
        return Err(Error::MissingField("max_tokens"));
    }
    let request = drop_unsupported_params(request, context)?;
    let request = translate_thinking(request, &context.thinking)?;
    let context_management = request
        .params
        .context_management
        .clone()
        .map(map_openai_context_management_to_anthropic);
    let messages = if has_advisor_tool(request.params.tools.as_deref()) {
        request.messages
    } else if context.drop_params {
        drop_unpaired_advisor_blocks(request.messages, &request.model)
    } else {
        strip_advisor_blocks(request.messages)
    };
    let messages = strip_encrypted_reasoning_blocks(messages);
    let messages = if (context.claude_base_model || is_claude_model(&request.model))
        && !context.keeps_unsigned_thinking
    {
        strip_unsigned_thinking_blocks(messages)
    } else {
        messages
    };
    Ok(MessagesRequest {
        messages,
        params: MessagesOptionalParams {
            context_management,
            extra: without_null_safeguards(request.params.extra),
            ..request.params
        },
        ..request
    })
}

pub fn is_claude_model(model: &str) -> bool {
    model.to_lowercase().contains("claude")
}

fn without_null_safeguards(extra: Map<String, Value>) -> Map<String, Value> {
    extra
        .into_iter()
        .filter(|(key, value)| key != "safeguards" || !value.is_null())
        .collect()
}

pub(crate) fn update_headers_with_anthropic_beta(
    headers: Headers,
    request: &MessagesRequest,
) -> Headers {
    merge_beta_headers(headers, feature_betas(request))
}

pub(crate) fn update_headers_with_safeguards_beta(
    headers: Headers,
    request: &MessagesRequest,
    provider: BetaProvider,
) -> Headers {
    merge_beta_headers(
        headers,
        feature_betas(request).union(on_provider(mapped_host_betas(&request.params), provider)),
    )
}

/// The betas a request needs on a host with a column in the beta map, filtered and renamed
/// through that column.
pub(crate) fn provider_feature_betas(request: &MessagesRequest, provider: BetaProvider) -> BetaSet {
    on_provider(
        feature_betas(request).union(mapped_host_betas(&request.params)),
        provider,
    )
}

fn on_provider(betas: BetaSet, provider: BetaProvider) -> BetaSet {
    betas.iter().filter_map(|beta| beta.on(provider)).collect()
}

fn mapped_host_betas(params: &MessagesOptionalParams) -> BetaSet {
    carries_safeguards(params)
        .then_some(AnthropicBeta::DangerousToolUse20260903)
        .into_iter()
        .collect()
}

fn feature_betas(request: &MessagesRequest) -> BetaSet {
    let params = &request.params;
    let tools = params.tools.as_deref();
    [
        requires_native_compaction_beta(params.compaction.as_ref(), &request.messages)
            .then_some(AnthropicBeta::Compact20260904),
        uses_structured_output(params).then_some(AnthropicBeta::StructuredOutputs20251113),
        (params.speed == Some(Recognized::Known(Speed::Fast)))
            .then_some(AnthropicBeta::FastMode20260201),
        messages_carry_output_config(&request.messages)
            .then_some(AnthropicBeta::PerTurnControl20260701),
        has_advisor_tool(tools).then_some(AnthropicBeta::AdvisorTool20260301),
        is_tool_search_used(tools).then_some(AnthropicBeta::AdvancedToolUse20251120),
    ]
    .into_iter()
    .flatten()
    .chain(context_management_betas(params.context_management.as_ref()))
    .collect()
}

fn is_compact_edit(edit: &Recognized<ContextEdit>) -> bool {
    matches!(edit, Recognized::Known(ContextEdit::Compact { .. }))
}

fn context_management_betas(
    context_management: Option<&Recognized<ContextManagement>>,
) -> impl Iterator<Item = AnthropicBeta> {
    let edits = context_management
        .and_then(Recognized::known)
        .and_then(|context_management| context_management.edits.as_deref())
        .unwrap_or_default();
    let compact = edits.iter().any(is_compact_edit);
    let other = edits.iter().any(|edit| !is_compact_edit(edit));
    compact
        .then_some(AnthropicBeta::Compact20260112)
        .into_iter()
        .chain(other.then_some(AnthropicBeta::ContextManagement20250627))
}

fn uses_structured_output(params: &MessagesOptionalParams) -> bool {
    params.output_format.is_some()
        || params
            .output_config
            .as_ref()
            .and_then(Recognized::known)
            .is_some_and(|config| config.format.is_some())
}

fn carries_safeguards(params: &MessagesOptionalParams) -> bool {
    params
        .extra
        .get("safeguards")
        .is_some_and(|value| !value.is_null())
}

fn messages_carry_output_config(messages: &[Message]) -> bool {
    messages
        .iter()
        .any(|message| message.extra.contains_key("output_config"))
}

fn unsupported_param(model: &str, param: &str, value: &str, hint: &str) -> Error {
    Error::InvalidRequest(crate::ErrorDetail::UnsupportedParameter {
        model: model.into(),
        param: param.into(),
        value: value.into(),
        hint: hint.into(),
    })
}

fn drop_unsupported_params(
    request: MessagesRequest,
    context: &MessagesTransformContext,
) -> Result<MessagesRequest, Error> {
    let capabilities = &context.thinking.capabilities;
    let model = request.model.clone();
    let reject = |param: &str, value: String, hint: &str| -> Result<(), Error> {
        if context.drop_params {
            return Ok(());
        }
        Err(unsupported_param(&model, param, &value, hint))
    };
    let params = request.params;
    let speed = match &params.speed {
        Some(speed) if !capabilities.supports_speed => {
            reject("speed", format!("'{}'", speed_text(speed)), "")?;
            None
        }
        _ => params.speed.clone(),
    };
    if capabilities.supports_sampling_params {
        return Ok(MessagesRequest {
            params: MessagesOptionalParams { speed, ..params },
            ..request
        });
    }
    let temperature = match params.temperature {
        Some(temperature) if temperature != 1.0 => {
            reject(
                "temperature",
                json!(temperature).to_string(),
                "Only temperature=1 is supported. ",
            )?;
            None
        }
        temperature => temperature,
    };
    if let Some(top_p) = params.top_p {
        reject("top_p", json!(top_p).to_string(), "")?;
    }
    if let Some(top_k) = params.top_k {
        reject("top_k", json!(top_k).to_string(), "")?;
    }
    Ok(MessagesRequest {
        params: MessagesOptionalParams {
            speed,
            temperature,
            top_p: None,
            top_k: None,
            ..params
        },
        ..request
    })
}

fn is_foundry_host(host: &str) -> bool {
    FOUNDRY_HOST_SUFFIXES
        .iter()
        .any(|suffix| host == *suffix || host.ends_with(&format!(".{suffix}")))
}

fn replays_unsigned_thinking(host: &str) -> bool {
    UNSIGNED_THINKING_HOST_SUFFIXES
        .iter()
        .any(|suffix| host == *suffix || host.ends_with(&format!(".{suffix}")))
}

fn serves_anthropic_api_versions(url: &str) -> bool {
    url::Url::parse(url).is_ok_and(|url| {
        url.host_str()
            .is_some_and(|host| host == ANTHROPIC_API_HOST || is_foundry_host(host))
    })
}

fn requested_api_version(headers: &Headers) -> &str {
    header_value(headers, VERSION_HEADER).map_or(API_VERSION, str::trim)
}

pub(crate) fn drop_sampling_params_removed_by_requested_version(
    request: MessagesRequest,
    headers: &Headers,
    drop_params: bool,
) -> Result<MessagesRequest, Error> {
    drop_sampling_params_removed_by_version(request, requested_api_version(headers), drop_params)
}

pub(crate) fn drop_sampling_params_removed_by_version(
    request: MessagesRequest,
    api_version: &str,
    drop_params: bool,
) -> Result<MessagesRequest, Error> {
    if !removes_sampling_params(api_version) {
        return Ok(request);
    }
    let params = &request.params;
    let first_sent = [
        ("temperature", params.temperature.map(|value| json!(value))),
        ("top_p", params.top_p.map(|value| json!(value))),
        ("top_k", params.top_k.map(|value| json!(value))),
    ]
    .into_iter()
    .find_map(|(param, value)| Some((param, value?)));
    if let (Some((param, value)), false) = (first_sent, drop_params) {
        return Err(unsupported_param(
            &request.model,
            param,
            &value.to_string(),
            &format!("anthropic-version {api_version} removed temperature, top_p and top_k. "),
        ));
    }
    Ok(MessagesRequest {
        params: MessagesOptionalParams {
            temperature: None,
            top_p: None,
            top_k: None,
            ..request.params
        },
        ..request
    })
}

fn removes_sampling_params(api_version: &str) -> bool {
    is_dated_version(api_version) && api_version >= FIRST_VERSION_WITHOUT_SAMPLING_PARAMS
}

fn is_dated_version(version: &str) -> bool {
    version.len() == 10
        && version
            .bytes()
            .enumerate()
            .all(|(index, byte)| match index {
                4 | 7 => byte == b'-',
                _ => byte.is_ascii_digit(),
            })
}

fn speed_text(speed: &Recognized<Speed>) -> String {
    match speed {
        Recognized::Known(speed) => <&'static str>::from(*speed).to_string(),
        Recognized::Unrecognized(Value::String(text)) => text.clone(),
        Recognized::Unrecognized(other) => other.to_string(),
    }
}

fn compact_edit_from_openai(entry: &Map<String, Value>) -> Option<ContextEdit> {
    if entry.get("type").and_then(Value::as_str) != Some("compaction") {
        return None;
    }
    let trigger = entry
        .get("compact_threshold")
        .and_then(Value::as_f64)
        .map(|threshold| json!({"type": "input_tokens", "value": threshold as i64}));
    let passthrough = entry
        .iter()
        .filter(|(key, _)| !matches!(key.as_str(), "type" | "compact_threshold"))
        .map(|(key, value)| (key.clone(), value.clone()));
    Some(ContextEdit::Compact {
        extra: trigger
            .map(|trigger| ("trigger".to_string(), trigger))
            .into_iter()
            .chain(passthrough)
            .collect(),
    })
}

/// An OpenAI-style `context_management` list becomes Anthropic `edits` when it holds
/// compaction entries. Anything else, native edits included, is sent as it came.
pub fn map_openai_context_management_to_anthropic(
    context_management: Recognized<ContextManagement>,
) -> Recognized<ContextManagement> {
    let Recognized::Unrecognized(Value::Array(entries)) = &context_management else {
        return context_management;
    };
    let edits: Vec<Recognized<ContextEdit>> = entries
        .iter()
        .filter_map(Value::as_object)
        .filter_map(compact_edit_from_openai)
        .map(Recognized::Known)
        .collect();
    if edits.is_empty() {
        return context_management;
    }
    Recognized::Known(ContextManagement {
        edits: Some(edits),
        extra: Map::new(),
    })
}

#[cfg(test)]
mod tests {
    use crate::base_llm::messages::context::{
        MessagesModelCapabilities, ThinkingBudgets, ThinkingContext,
    };
    use std::process::Command;

    use rstest::{fixture, rstest};

    use super::*;
    use crate::anthropic::common_utils::ENCRYPTED_REASONING_SIGNATURE_PREFIX;

    type Env = &'static [(&'static str, &'static str)];

    const OAUTH_TOKEN: &str = "sk-ant-oat01-token";
    const OAUTH_BEARER: &str = "Bearer sk-ant-oat01-token";
    const OAUTH_BETA: &str = "oauth-2025-04-20";
    const BROWSER_ACCESS: (&str, &str) = ("anthropic-dangerous-direct-browser-access", "true");
    const LOW_BUDGET_ENV: &str = "DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET";
    const PROCESS_ENV_PROBE: &str = "LITELLM_MESSAGES_TRANSFORM_CONTEXT_PROBE";

    fn merged(base: Value, fields: Value) -> Value {
        Value::Object(
            base.as_object()
                .unwrap()
                .clone()
                .into_iter()
                .chain(fields.as_object().unwrap().clone())
                .collect(),
        )
    }

    fn body(fields: Value) -> Value {
        merged(
            json!({
                "model": "claude",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": "Hello"}]
            }),
            fields,
        )
    }

    fn request(fields: Value) -> MessagesRequest {
        serde_json::from_value(body(fields)).unwrap()
    }

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn env(vars: Env) -> impl Fn(&str) -> Option<String> {
        move |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        }
    }

    fn headers(pairs: &[(&str, &str)]) -> Headers {
        pairs
            .iter()
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect()
    }

    fn transform(
        fields: Value,
        capabilities: MessagesModelCapabilities,
        drop_params: bool,
    ) -> Result<Value, Error> {
        ANTHROPIC_MESSAGES_CONFIG
            .transform_anthropic_messages_request(
                request(fields),
                &MessagesTransformContext::with_lookup(capabilities, drop_params, &no_env),
            )
            .map(|transformed| serde_json::to_value(transformed).unwrap())
    }

    fn upstream_body(
        url: &str,
        version: &[(&str, &str)],
        fields: Value,
        drop_params: bool,
    ) -> Result<Value, Error> {
        ANTHROPIC_MESSAGES_CONFIG
            .request_body(request(fields), url, &headers(version), drop_params)
            .map(|request| serde_json::to_value(request).unwrap())
    }

    fn versioned_body(
        version: &[(&str, &str)],
        fields: Value,
        drop_params: bool,
    ) -> Result<Value, Error> {
        upstream_body(
            "https://api.anthropic.com/v1/messages",
            version,
            fields,
            drop_params,
        )
    }

    #[rstest]
    #[case::unit_temperature(&[("anthropic-version", "2026-10-21")], json!({"temperature": 1.0}), json!({}))]
    #[case::any_header_case(&[("Anthropic-Version", "2026-10-21")], json!({"top_p": 0.9}), json!({}))]
    #[case::padded_header(&[("anthropic-version", " 2026-10-21 ")], json!({"top_k": 40}), json!({}))]
    #[case::every_sampling_param_keeping_the_rest(
        &[("anthropic-version", "2026-10-21")],
        json!({"temperature": 0.3, "top_p": 0.9, "top_k": 40, "stream": true}),
        json!({"stream": true})
    )]
    #[case::later_dated_version(&[("anthropic-version", "2027-01-01")], json!({"top_k": 40}), json!({}))]
    fn sampling_params_are_dropped_under_an_api_version_that_removed_them(
        #[case] version: &[(&str, &str)],
        #[case] fields: Value,
        #[case] expected: Value,
    ) {
        assert_eq!(versioned_body(version, fields, true), Ok(body(expected)));
    }

    #[rstest]
    #[case::sdk_1(&[("anthropic-version", "2023-06-01")])]
    #[case::default_version(&[])]
    #[case::day_before(&[("anthropic-version", "2026-10-20")])]
    #[case::undated(&[("anthropic-version", "latest")])]
    fn sampling_params_reach_an_api_version_that_has_them(
        #[case] version: &[(&str, &str)],
        #[values(false, true)] drop_params: bool,
    ) {
        let fields = json!({"temperature": 0.3, "top_p": 0.9, "top_k": 40});
        assert_eq!(
            versioned_body(version, fields.clone(), drop_params),
            Ok(body(fields))
        );
    }

    #[rstest]
    #[case::unit_temperature(
        "2026-10-21",
        json!({"temperature": 1.0}),
        "claude does not support temperature=1.0. anthropic-version 2026-10-21 removed temperature, top_p and top_k. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::top_k(
        "2026-10-21",
        json!({"top_k": 40}),
        "claude does not support top_k=40. anthropic-version 2026-10-21 removed temperature, top_p and top_k. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::top_p_ahead_of_top_k(
        "2026-10-21",
        json!({"top_p": 0.9, "top_k": 40}),
        "claude does not support top_p=0.9. anthropic-version 2026-10-21 removed temperature, top_p and top_k. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::later_dated_version(
        "2027-01-01",
        json!({"temperature": 0.3}),
        "claude does not support temperature=0.3. anthropic-version 2027-01-01 removed temperature, top_p and top_k. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    fn sampling_params_are_rejected_under_an_api_version_that_removed_them(
        #[case] version: &str,
        #[case] fields: Value,
        #[case] message: &str,
    ) {
        let Error::InvalidRequest(detail) =
            versioned_body(&[("anthropic-version", version)], fields, false).unwrap_err()
        else {
            panic!("expected an invalid request");
        };
        assert_eq!(detail.to_string(), message);
    }

    #[rstest]
    fn a_request_without_sampling_params_passes_an_api_version_that_removed_them() {
        assert_eq!(
            versioned_body(&[("anthropic-version", "2026-10-21")], json!({}), false),
            Ok(body(json!({})))
        );
    }

    #[rstest]
    #[case::deepseek("https://api.deepseek.com/anthropic/v1/messages")]
    #[case::minimax("https://api.minimax.io/anthropic/v1/messages")]
    #[case::anthropic_lookalike_host("https://api.anthropic.com.gateway.test/v1/messages")]
    #[case::foundry_lookalike_host(
        "https://notservices.ai.azure.com.example/anthropic/v1/messages"
    )]
    fn sampling_params_reach_a_third_party_messages_api_under_any_api_version(
        #[case] url: &str,
        #[values(false, true)] drop_params: bool,
    ) {
        let fields = json!({"temperature": 0.2, "top_p": 0.9, "top_k": 40});
        assert_eq!(
            upstream_body(
                url,
                &[("anthropic-version", "2026-10-21")],
                fields.clone(),
                drop_params
            ),
            Ok(body(fields))
        );
    }

    #[rstest]
    #[case::services_host("https://team.services.ai.azure.com/anthropic/v1/messages")]
    #[case::cognitive_services_host(
        "https://team.cognitiveservices.azure.com/anthropic/v1/messages"
    )]
    #[case::openai_host("https://team.openai.azure.com/anthropic/v1/messages")]
    fn foundry_gates_sampling_params_like_anthropic_under_anthropic_version_2026_10_21(
        #[case] url: &str,
    ) {
        let version = &[("anthropic-version", "2026-10-21")];
        let fields = json!({"temperature": 0.2, "top_p": 0.9, "top_k": 40, "stream": true});
        assert_eq!(
            upstream_body(url, version, fields.clone(), true),
            Ok(body(json!({"stream": true})))
        );
        let Error::InvalidRequest(detail) = upstream_body(url, version, fields, false).unwrap_err()
        else {
            panic!("expected an invalid request");
        };
        assert!(detail.to_string().starts_with(
            "claude does not support temperature=0.2. anthropic-version 2026-10-21 removed"
        ));
    }

    fn advisor_history() -> Value {
        json!([
            {"role": "user", "content": "Build a worker pool."},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Let me consult the advisor."},
                {"type": "server_tool_use", "id": "srvtoolu_abc123", "name": "advisor", "input": {}},
                {"type": "advisor_tool_result", "tool_use_id": "srvtoolu_abc123", "content": {"type": "advisor_result", "text": "Use channels."}},
                {"type": "text", "text": "Here is the implementation."}
            ]}
        ])
    }

    #[fixture]
    fn unmapped() -> MessagesModelCapabilities {
        MessagesModelCapabilities::default()
    }

    fn tool_turn(opening: Option<Value>) -> Value {
        let pending: Vec<Value> = opening
            .into_iter()
            .chain([json!({"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {}})])
            .collect();
        json!([
            {"role": "user", "content": "List the files."},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "claude plan", "signature": "EqQBCkYIAxgCIkA_anthropic_signed"},
                {"type": "text", "text": "Draft."}
            ]},
            {"role": "user", "content": "Now list them."},
            {"role": "assistant", "content": pending},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "a.txt"}]}
        ])
    }

    #[rstest]
    #[case::empty(json!({"type": "thinking", "thinking": "open model plan", "signature": ""}))]
    #[case::null(json!({"type": "thinking", "thinking": "open model plan", "signature": null}))]
    #[case::missing(json!({"type": "thinking", "thinking": "open model plan"}))]
    fn unsigned_thinking_never_reaches_claude_even_on_the_pending_tool_turn(
        #[case] unsigned: Value,
        unmapped: MessagesModelCapabilities,
    ) {
        assert_eq!(
            transform(
                json!({"messages": tool_turn(Some(unsigned))}),
                unmapped,
                false
            ),
            Ok(body(json!({"messages": tool_turn(None)})))
        );
    }

    #[rstest]
    #[case::anthropic("https://api.anthropic.com", true)]
    #[case::gateway("https://llm-gateway.example.com/anthropic", true)]
    #[case::foundry("https://example.services.ai.azure.com/anthropic", true)]
    #[case::deepseek("https://api.deepseek.com/anthropic", false)]
    #[case::z_ai("https://api.z.ai/api/anthropic", false)]
    fn only_an_anthropic_compatible_host_gets_unsigned_thinking_back(
        #[case] api_base: &str,
        #[case] checks: bool,
    ) {
        assert_eq!(
            ANTHROPIC_MESSAGES_CONFIG.checks_claude_signatures(Some(api_base), &|_| None),
            checks
        );
    }

    #[rstest]
    fn unsigned_thinking_is_still_replayed_to_an_open_model(unmapped: MessagesModelCapabilities) {
        let messages = tool_turn(Some(
            json!({"type": "thinking", "thinking": "open model plan", "signature": ""}),
        ));
        assert_eq!(
            transform(
                json!({"model": "deepseek-v4-pro", "messages": messages.clone()}),
                unmapped,
                false
            ),
            Ok(body(
                json!({"model": "deepseek-v4-pro", "messages": messages})
            ))
        );
    }

    #[fixture]
    fn sampling_removed() -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            supports_sampling_params: false,
            ..Default::default()
        }
    }

    #[fixture]
    fn fast_mode() -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            supports_speed: true,
            ..Default::default()
        }
    }

    #[rstest]
    #[case::alone(json!({"max_tokens": null}))]
    #[case::ahead_of_the_param_gate(json!({"max_tokens": null, "speed": "fast"}))]
    fn missing_max_tokens_is_rejected(#[case] fields: Value, unmapped: MessagesModelCapabilities) {
        assert_eq!(
            transform(fields, unmapped, false),
            Err(Error::MissingField("max_tokens"))
        );
    }

    #[rstest]
    #[case::sampling_params_on_a_sampling_model(
        unmapped(),
        false,
        json!({"temperature": 0.3, "top_p": 0.9, "top_k": 40})
    )]
    #[case::sampling_params_on_a_sampling_model_under_drop_params(
        unmapped(),
        true,
        json!({"temperature": 0.3, "top_p": 0.9, "top_k": 40})
    )]
    #[case::unit_temperature_on_a_sampling_removed_model(
        sampling_removed(),
        false,
        json!({"temperature": 1.0})
    )]
    #[case::unit_temperature_on_a_sampling_removed_model_under_drop_params(
        sampling_removed(),
        true,
        json!({"temperature": 1.0})
    )]
    #[case::speed_on_a_fast_mode_model(fast_mode(), false, json!({"speed": "fast"}))]
    #[case::speed_on_a_fast_mode_model_under_drop_params(fast_mode(), true, json!({"speed": "fast"}))]
    #[case::native_context_management_edits(unmapped(), false, json!({"context_management": {"edits": [{
        "type": "clear_tool_uses_20250919",
        "trigger": {"type": "input_tokens", "value": 30000},
        "keep": {"type": "tool_uses", "value": 3},
        "clear_at_least": {"type": "input_tokens", "value": 5000},
        "exclude_tools": ["web_search"],
        "clear_tool_inputs": false
    }]}}))]
    #[case::first_party_billing_header_system_block(unmapped(), false, json!({"system": [
        {"type": "text", "text": "x-anthropic-billing-header: cc_version=1"},
        {"type": "text", "text": "real system prompt"}
    ]}))]
    #[case::anthropic_signed_reasoning_history(unmapped(), false, json!({"messages": [
        {"role": "user", "content": "Solve it."},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "plan", "signature": "EqQBCkYIAxgCIkA_anthropic_signed"},
            {"type": "redacted_thinking", "data": "EmwKAhgBEgy_anthropic_minted"},
            {"type": "text", "text": "The answer."}
        ]}
    ]}))]
    #[case::advisor_history_alongside_the_advisor_tool(unmapped(), false, json!({
        "messages": advisor_history(),
        "tools": [{"type": "advisor_20260301", "name": "advisor"}]
    }))]
    fn request_is_forwarded_unchanged(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] drop_params: bool,
        #[case] fields: Value,
    ) {
        assert_eq!(
            transform(fields.clone(), capabilities, drop_params),
            Ok(body(fields))
        );
    }

    #[rstest]
    #[case::temperature(sampling_removed(), json!({"temperature": 0.3}), json!({}))]
    #[case::top_p(sampling_removed(), json!({"top_p": 0.9}), json!({}))]
    #[case::top_k(sampling_removed(), json!({"top_k": 40}), json!({}))]
    #[case::every_sampling_param_keeping_the_rest(
        sampling_removed(),
        json!({"temperature": 0.3, "top_p": 0.9, "top_k": 40, "stream": true}),
        json!({"stream": true})
    )]
    #[case::speed_on_a_sampling_model(
        unmapped(),
        json!({"speed": "fast", "temperature": 0.5}),
        json!({"temperature": 0.5})
    )]
    #[case::speed_on_a_sampling_removed_model(
        sampling_removed(),
        json!({"speed": "fast", "temperature": 1.0}),
        json!({"temperature": 1.0})
    )]
    fn removed_params_are_dropped_under_drop_params(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] fields: Value,
        #[case] expected: Value,
    ) {
        assert_eq!(transform(fields, capabilities, true), Ok(body(expected)));
    }

    #[rstest]
    #[case::temperature(
        sampling_removed(),
        json!({"temperature": 0.3}),
        "claude does not support temperature=0.3. Only temperature=1 is supported. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::temperature_just_below_one(
        sampling_removed(),
        json!({"temperature": 0.99}),
        "claude does not support temperature=0.99. Only temperature=1 is supported. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::whole_number_temperature_keeps_its_decimal(
        sampling_removed(),
        json!({"temperature": 2.0}),
        "claude does not support temperature=2.0. Only temperature=1 is supported. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::top_p(
        sampling_removed(),
        json!({"top_p": 0.9}),
        "claude does not support top_p=0.9. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::top_k(
        sampling_removed(),
        json!({"top_k": 5}),
        "claude does not support top_k=5. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::top_k_next_to_unit_temperature(
        sampling_removed(),
        json!({"temperature": 1.0, "top_k": 5}),
        "claude does not support top_k=5. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::temperature_ahead_of_top_k(
        sampling_removed(),
        json!({"temperature": 0.5, "top_k": 5}),
        "claude does not support temperature=0.5. Only temperature=1 is supported. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::top_p_ahead_of_top_k(
        sampling_removed(),
        json!({"top_p": 0.9, "top_k": 5}),
        "claude does not support top_p=0.9. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::speed(
        unmapped(),
        json!({"speed": "fast"}),
        "claude does not support speed='fast'. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    #[case::speed_ahead_of_sampling_params(
        sampling_removed(),
        json!({"speed": "fast", "temperature": 0.5}),
        "claude does not support speed='fast'. To drop unsupported params, set `litellm.drop_params = True`."
    )]
    fn removed_params_are_rejected_without_drop_params(
        #[case] capabilities: MessagesModelCapabilities,
        #[case] fields: Value,
        #[case] message: &str,
    ) {
        let Error::InvalidRequest(detail) = transform(fields, capabilities, false).unwrap_err()
        else {
            panic!("expected an invalid request");
        };
        assert_eq!(detail.to_string(), message);
    }

    #[rstest]
    #[case::compaction_threshold(
        json!([{"type": "compaction", "compact_threshold": 200000}]),
        Some(json!({"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 200000}}]}))
    )]
    #[case::other_keys_pass_through(
        json!([{"type": "compaction", "compact_threshold": 150000, "instructions": "Focus on preserving code snippets"}]),
        Some(json!({"edits": [{
            "type": "compact_20260112",
            "trigger": {"type": "input_tokens", "value": 150000},
            "instructions": "Focus on preserving code snippets"
        }]}))
    )]
    #[case::float_threshold_is_truncated(
        json!([{"type": "compaction", "compact_threshold": 150000.9}]),
        Some(json!({"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 150000}}]}))
    )]
    #[case::compaction_without_threshold(
        json!([{"type": "compaction"}]),
        Some(json!({"edits": [{"type": "compact_20260112"}]}))
    )]
    #[case::non_numeric_threshold_is_dropped(
        json!([{"type": "compaction", "compact_threshold": "150000"}]),
        Some(json!({"edits": [{"type": "compact_20260112"}]}))
    )]
    #[case::non_object_entries_are_skipped(
        json!([42, "compaction", null, [], {"type": "compaction", "compact_threshold": 1000}]),
        Some(json!({"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 1000}}]}))
    )]
    #[case::only_compaction_entries_are_mapped_in_order(
        json!([
            {"type": "compaction", "compact_threshold": 1000},
            {"type": "other", "compact_threshold": 5},
            {"type": "compaction", "instructions": "second"}
        ]),
        Some(json!({"edits": [
            {"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 1000}},
            {"type": "compact_20260112", "instructions": "second"}
        ]}))
    )]
    #[case::list_without_compaction(json!([{"type": "other"}]), None)]
    #[case::empty_list(json!([]), None)]
    #[case::anthropic_edits_pass_through(
        json!({"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 150000}}]}),
        None
    )]
    #[case::object_without_edits(json!({"type": "compaction"}), None)]
    #[case::scalar(json!("compaction"), None)]
    fn openai_context_management_maps_to_anthropic_edits(
        #[case] context_management: Value,
        #[case] mapped: Option<Value>,
    ) {
        let parsed: Recognized<ContextManagement> =
            serde_json::from_value(context_management.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(map_openai_context_management_to_anthropic(parsed)).unwrap(),
            mapped.unwrap_or(context_management)
        );
    }

    #[rstest]
    #[case::openai_list_is_mapped(
        json!([{"type": "compaction", "compact_threshold": 200000}]),
        json!({"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 200000}}]})
    )]
    #[case::unmappable_list_is_kept(json!([{"type": "other"}]), json!([{"type": "other"}]))]
    #[case::unmappable_object_is_kept(json!({"type": "other"}), json!({"type": "other"}))]
    fn context_management_reaches_the_wire(
        #[case] context_management: Value,
        #[case] expected: Value,
        unmapped: MessagesModelCapabilities,
    ) {
        assert_eq!(
            transform(
                json!({"context_management": context_management}),
                unmapped,
                false
            ),
            Ok(body(json!({"context_management": expected})))
        );
    }

    #[rstest]
    #[case::without_tools(json!({}))]
    #[case::with_only_other_tools(json!({"tools": [{"name": "get_weather", "input_schema": {"type": "object"}}]}))]
    fn advisor_history_is_stripped_without_the_advisor_tool(
        #[case] tools: Value,
        unmapped: MessagesModelCapabilities,
    ) {
        let stripped = json!([
            {"role": "user", "content": "Build a worker pool."},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Let me consult the advisor."},
                {"type": "text", "text": "Here is the implementation."}
            ]}
        ]);
        assert_eq!(
            transform(
                merged(tools.clone(), json!({"messages": advisor_history()})),
                unmapped,
                false
            ),
            Ok(body(merged(tools, json!({"messages": stripped}))))
        );
    }

    fn web_search_use() -> Value {
        json!({"type": "server_tool_use", "id": "srvtoolu_ws", "name": "web_search", "input": {"query": "pools"}})
    }

    #[derive(Clone, Default)]
    struct Warnings(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    impl litellm_tracing::Sink for Warnings {
        fn enabled(&self, metadata: &litellm_tracing::Metadata<'_>) -> bool {
            *metadata.level() == litellm_tracing::Level::WARN
        }

        fn emit(&self, record: &litellm_tracing::Record) {
            self.0.lock().unwrap().push(record.message.clone());
        }
    }

    const DROPPED_ONE_ADVISOR_BLOCK: &str = "Dropping 1 advisor block(s) from the message history for model=claude (drop_params=True): their id is not a non-empty string or matches no other advisor block, so the provider would reject them.";

    #[rstest]
    #[case::unmatched_result_kept_without_drop_params(
        json!([{"type": "advisor_tool_result", "tool_use_id": "srvtoolu_2", "content": "Advice."}]),
        false,
        json!([{"type": "advisor_tool_result", "tool_use_id": "srvtoolu_2", "content": "Advice."}]),
        &[]
    )]
    #[case::unmatched_result_dropped_under_drop_params(
        json!([{"type": "advisor_tool_result", "tool_use_id": "srvtoolu_2", "content": "Advice."}]),
        true,
        json!([]),
        &[DROPPED_ONE_ADVISOR_BLOCK]
    )]
    #[case::empty_id_kept_without_drop_params(
        json!([{"type": "advisor_tool_result", "tool_use_id": "", "content": "Advice."}]),
        false,
        json!([{"type": "advisor_tool_result", "tool_use_id": "", "content": "Advice."}]),
        &[]
    )]
    #[case::empty_id_dropped_under_drop_params(
        json!([{"type": "advisor_tool_result", "tool_use_id": "", "content": "Advice."}]),
        true,
        json!([]),
        &[DROPPED_ONE_ADVISOR_BLOCK]
    )]
    #[case::paired_result_stripped_without_a_warning_under_drop_params(
        json!([{"type": "advisor_tool_result", "tool_use_id": "srvtoolu_1", "content": "Advice."}]),
        true,
        json!([]),
        &[]
    )]
    fn advisor_history_left_unpaired_is_dropped_only_under_drop_params(
        #[case] unpaired: Value,
        #[case] drop_params: bool,
        #[case] kept: Value,
        #[case] warned: &[&str],
        unmapped: MessagesModelCapabilities,
    ) {
        let history = |advisor_blocks: Vec<Value>| {
            let content = [
                advisor_blocks,
                vec![web_search_use(), json!({"type": "text", "text": "Done."})],
            ]
            .concat();
            json!([
                {"role": "user", "content": "Build a worker pool."},
                {"role": "assistant", "content": content}
            ])
        };
        let sent = history(
            [
                vec![json!({"type": "server_tool_use", "id": "srvtoolu_1", "name": "advisor", "input": {}})],
                unpaired.as_array().unwrap().clone(),
            ]
            .concat(),
        );
        let warnings = Warnings::default();
        let transformed = litellm_tracing::Logger::new(warnings.clone())
            .scope(|| transform(json!({"messages": sent}), unmapped, drop_params));
        assert_eq!(
            transformed,
            Ok(body(
                json!({"messages": history(kept.as_array().unwrap().clone())})
            ))
        );
        assert_eq!(*warnings.0.lock().unwrap(), warned);
    }

    #[rstest]
    fn bridge_minted_reasoning_is_stripped_from_the_wire(unmapped: MessagesModelCapabilities) {
        let messages = json!([
            {"role": "user", "content": "Solve it."},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "plan", "signature": format!("{ENCRYPTED_REASONING_SIGNATURE_PREFIX}gAAAA_1")},
                {"type": "redacted_thinking", "data": format!("{ENCRYPTED_REASONING_SIGNATURE_PREFIX}gAAAA_2")},
                {"type": "text", "text": "The answer."}
            ]},
            {"role": "user", "content": "And the next one?"}
        ]);
        assert_eq!(
            transform(json!({"messages": messages}), unmapped, false),
            Ok(body(json!({"messages": [
                {"role": "user", "content": "Solve it."},
                {"role": "assistant", "content": [{"type": "text", "text": "The answer."}]},
                {"role": "user", "content": "And the next one?"}
            ]})))
        );
    }

    #[test]
    fn thinking_is_translated_with_the_context_budgets() {
        let context = MessagesTransformContext::with_lookup(
            MessagesModelCapabilities {
                supports_reasoning: true,
                ..Default::default()
            },
            false,
            &env(&[(LOW_BUDGET_ENV, "2000")]),
        );
        let transformed = ANTHROPIC_MESSAGES_CONFIG
            .transform_anthropic_messages_request(
                request(json!({"max_tokens": 4096, "reasoning_effort": "low"})),
                &context,
            )
            .map(|transformed| serde_json::to_value(transformed).unwrap());
        assert_eq!(
            transformed,
            Ok(body(json!({
                "max_tokens": 4096,
                "thinking": {"type": "enabled", "budget_tokens": 2000}
            })))
        );
    }

    #[test]
    fn new_reads_thinking_budgets_from_the_process_environment() {
        if std::env::var_os(PROCESS_ENV_PROBE).is_some() {
            assert_eq!(
                MessagesTransformContext::new(sampling_removed(), true),
                MessagesTransformContext {
                    thinking: ThinkingContext {
                        capabilities: sampling_removed(),
                        budgets: ThinkingBudgets {
                            low: 2000,
                            ..ThinkingBudgets::default()
                        },
                        drop_params: true,
                    },
                    drop_params: true,
                    claude_base_model: false,
                    keeps_unsigned_thinking: false,
                }
            );
            return;
        }
        let (_, test_path) = concat!(
            module_path!(),
            "::new_reads_thinking_budgets_from_the_process_environment"
        )
        .split_once("::")
        .unwrap();
        let other_tiers = ["MINIMAL", "MEDIUM", "HIGH", "XHIGH", "MAX"]
            .map(|tier| format!("DEFAULT_REASONING_EFFORT_{tier}_THINKING_BUDGET"));
        let output = other_tiers
            .iter()
            .fold(
                Command::new(std::env::current_exe().unwrap()),
                |mut command, name| {
                    command.env_remove(name);
                    command
                },
            )
            .args([test_path, "--exact"])
            .env(PROCESS_ENV_PROBE, "1")
            .env(LOW_BUDGET_ENV, "2000")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[rstest]
    #[case::public_endpoint(None, &[], "https://api.anthropic.com/v1/messages")]
    #[case::base_url_env(
        None,
        &[(ANTHROPIC_BASE_URL_ENV, "https://custom.example.com")],
        "https://custom.example.com/v1/messages"
    )]
    #[case::custom_base(Some("https://proxy.internal"), &[], "https://proxy.internal/v1/messages")]
    #[case::trailing_slash(Some("https://proxy.internal/"), &[], "https://proxy.internal/v1/messages")]
    #[case::complete_endpoint(
        Some("https://proxy.internal/v1/messages"),
        &[],
        "https://proxy.internal/v1/messages"
    )]
    #[case::complete_endpoint_with_trailing_slash(
        Some("https://proxy.internal/v1/messages/"),
        &[],
        "https://proxy.internal/v1/messages"
    )]
    fn complete_url_ends_in_the_messages_path(
        #[case] api_base: Option<&str>,
        #[case] vars: Env,
        #[case] expected: &str,
    ) {
        assert_eq!(
            ANTHROPIC_MESSAGES_CONFIG.get_complete_url(
                api_base,
                "claude",
                &LitellmParams::default(),
                false,
                &env(vars),
            ),
            Ok(expected.to_string())
        );
    }

    fn betas(values: &[&str]) -> BetaSet {
        values.join(",").parse().unwrap()
    }

    fn validated(
        forwarded: &[(&str, &str)],
        api_key: Option<&str>,
        vars: Env,
    ) -> Result<ValidatedEnvironment, Error> {
        ANTHROPIC_MESSAGES_CONFIG.validate_environment(
            headers(forwarded),
            api_key,
            "claude",
            &LitellmParams::default(),
            &env(vars),
        )
    }

    fn credential(auth: &AuthScheme) -> Option<(&'static str, &str)> {
        match auth {
            AuthScheme::Credential { placement, secret } => {
                Some((placement.header_name(), secret.expose()))
            }
            AuthScheme::Forwarded => None,
            other => panic!("unexpected auth scheme {other:?}"),
        }
    }

    #[rstest]
    #[case::forwarded_oauth_bearer(
        &[("anthropic-version", "2023-06-01"), ("X-Api-Key", "sk-caller"), ("Authorization", OAUTH_BEARER)],
        Some("sk-deployment"),
        &[("ANTHROPIC_API_KEY", "sk-env")],
        &[("anthropic-version", "2023-06-01"), ("anthropic-beta", OAUTH_BETA), BROWSER_ACCESS],
        Some(("Authorization", OAUTH_TOKEN)),
    )]
    #[case::oauth_api_key(
        &[("x-api-key", OAUTH_TOKEN), ("anthropic-beta", "web-search-2025-03-05")],
        Some(OAUTH_TOKEN),
        &[],
        &[("anthropic-beta", "oauth-2025-04-20,web-search-2025-03-05"), BROWSER_ACCESS],
        Some(("Authorization", OAUTH_TOKEN)),
    )]
    #[case::forwarded_x_api_key_is_kept_over_the_deployment_key(
        &[("X-API-KEY", "caller-key")],
        Some("sk-other"),
        &[("ANTHROPIC_API_KEY", "sk-env")],
        &[("X-API-KEY", "caller-key")],
        None,
    )]
    #[case::forwarded_non_oauth_bearer_is_kept(
        &[("Authorization", "Bearer some-proxy-token")],
        Some("sk-ant-api03-regular"),
        &[],
        &[("Authorization", "Bearer some-proxy-token")],
        None,
    )]
    #[case::oauth_token_without_the_bearer_scheme_is_kept(
        &[("authorization", OAUTH_TOKEN)],
        None,
        &[],
        &[("authorization", OAUTH_TOKEN)],
        None,
    )]
    #[case::api_key_param(
        &[("anthropic-beta", "web-search-2025-03-05")],
        Some("sk-param"),
        &[("ANTHROPIC_API_KEY", "sk-env"), ("ANTHROPIC_AUTH_TOKEN", "env-token")],
        &[("anthropic-beta", "web-search-2025-03-05")],
        Some(("x-api-key", "sk-param")),
    )]
    #[case::env_key_when_the_param_is_blank(
        &[],
        Some("  "),
        &[("ANTHROPIC_API_KEY", "sk-env"), ("ANTHROPIC_AUTH_TOKEN", "env-token")],
        &[],
        Some(("x-api-key", "sk-env")),
    )]
    #[case::auth_token_when_no_key_is_set(
        &[],
        None,
        &[("ANTHROPIC_API_KEY", " \t"), ("ANTHROPIC_AUTH_TOKEN", "env-token")],
        &[],
        Some(("Authorization", "env-token")),
    )]
    #[case::oauth_env_key_as_a_bearer(
        &[],
        None,
        &[("ANTHROPIC_API_KEY", "sk-ant-oat01-env")],
        &[],
        Some(("Authorization", "sk-ant-oat01-env")),
    )]
    fn validate_environment_shapes_the_headers_and_names_the_credential(
        #[case] forwarded: &[(&str, &str)],
        #[case] api_key: Option<&str>,
        #[case] vars: Env,
        #[case] expected_headers: &[(&str, &str)],
        #[case] expected_credential: Option<(&str, &str)>,
    ) {
        let environment = validated(forwarded, api_key, vars).unwrap();
        assert_eq!(environment.headers, headers(expected_headers));
        assert_eq!(credential(&environment.auth), expected_credential);
    }

    #[rstest]
    #[case::no_credentials(&[], None, &[])]
    #[case::empty_api_key(&[], Some(""), &[])]
    #[case::whitespace_only_env_values(&[], None, &[("ANTHROPIC_API_KEY", "  "), ("ANTHROPIC_AUTH_TOKEN", " \t")])]
    #[case::unrelated_forwarded_headers(&[("anthropic-beta", "web-search-2025-03-05")], None, &[])]
    fn missing_credentials_are_an_auth_error(
        #[case] forwarded: &[(&str, &str)],
        #[case] api_key: Option<&str>,
        #[case] vars: Env,
    ) {
        assert!(matches!(
            validated(forwarded, api_key, vars),
            Err(Error::Auth(litellm_auth::Error::MissingApiKey {
                provider: "Anthropic",
                environment_variable: "ANTHROPIC_API_KEY",
            }))
        ));
    }

    #[rstest]
    #[case::no_features(json!({}), &[])]
    #[case::output_format(json!({"output_format": {"type": "json_schema"}}), &["structured-outputs-2025-11-13"])]
    #[case::null_output_format(json!({"output_format": null}), &[])]
    #[case::output_config_format(
        json!({"output_config": {"format": {"type": "json_schema"}, "effort": "xhigh"}}),
        &["structured-outputs-2025-11-13"]
    )]
    #[case::null_output_config_format(json!({"output_config": {"format": null}}), &[])]
    #[case::top_level_output_config_without_format(json!({"output_config": {"effort": "high"}}), &[])]
    #[case::fast_speed(json!({"speed": "fast"}), &["fast-mode-2026-02-01"])]
    #[case::standard_speed(json!({"speed": "standard"}), &[])]
    #[case::unknown_speed(json!({"speed": "turbo"}), &[])]
    #[case::compaction_param(json!({"compaction": {"enabled": true}}), &["compact-2026-09-04"])]
    #[case::empty_compaction_param(json!({"compaction": {}}), &["compact-2026-09-04"])]
    #[case::signed_compaction_block_in_history(
        json!({"messages": [
            {"role": "assistant", "content": [{"type": "compaction", "content": "summary", "signature": "sig"}]},
            {"role": "user", "content": "Continue"},
        ]}),
        &["compact-2026-09-04"]
    )]
    #[case::unsigned_compaction_block_in_history(
        json!({"messages": [
            {"role": "assistant", "content": [{"type": "compaction", "content": "summary", "signature": ""}]},
            {"role": "user", "content": "Continue"},
        ]}),
        &[]
    )]
    #[case::advisor_tool(
        json!({"tools": [{"type": "advisor_20260301", "name": "advisor", "model": "claude-opus-4-6"}]}),
        &["advisor-tool-2026-03-01"]
    )]
    #[case::no_tools(json!({"tools": []}), &[])]
    #[case::regex_tool_search(
        json!({"tools": [{"type": "tool_search_tool_regex_20251119"}]}),
        &["advanced-tool-use-2025-11-20"]
    )]
    #[case::bm25_tool_search(
        json!({"tools": [{"type": "tool_search_tool_bm25_20251119"}]}),
        &["advanced-tool-use-2025-11-20"]
    )]
    #[case::unrelated_server_tool(json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}), &[])]
    #[case::only_compact_edits(
        json!({"context_management": {"edits": [{"type": "compact_20260112"}]}}),
        &["compact-2026-01-12"]
    )]
    #[case::only_other_edits(
        json!({"context_management": {"edits": [{"type": "clear_tool_uses_20250919", "keep": {"type": "tool_uses", "value": 3}}]}}),
        &["context-management-2025-06-27"]
    )]
    #[case::compact_and_other_edits(
        json!({"context_management": {"edits": [{"type": "compact_20260112"}, {"type": "clear_tool_uses_20250919"}]}}),
        &["compact-2026-01-12", "context-management-2025-06-27"]
    )]
    #[case::edit_without_a_type(json!({"context_management": {"edits": [{}]}}), &["context-management-2025-06-27"])]
    #[case::unknown_edit_type(json!({"context_management": {"edits": [{"type": "future"}]}}), &["context-management-2025-06-27"])]
    #[case::empty_edits(json!({"context_management": {"edits": []}}), &[])]
    #[case::context_management_without_edits(json!({"context_management": {}}), &[])]
    #[case::unmapped_openai_context_management(json!({"context_management": [{"type": "other"}]}), &[])]
    #[case::per_message_output_config(
        json!({"messages": [{"role": "user", "content": "hi", "output_config": {"effort": "low"}}]}),
        &["per-turn-control-2026-07-01"]
    )]
    #[case::per_message_null_output_config(
        json!({"messages": [{"role": "user", "content": "hi", "output_config": null}]}),
        &["per-turn-control-2026-07-01"]
    )]
    #[case::safeguards(
        json!({"safeguards": [{"type": "dangerous_tool_use", "classifier_context": {"v": 1, "permission_mode": "auto"}}]}),
        &[]
    )]
    fn feature_betas_follow_the_request(#[case] fields: Value, #[case] expected: &[&str]) {
        assert_eq!(feature_betas(&request(fields)), betas(expected));
    }

    #[rstest]
    #[case::anthropic(BetaProvider::Anthropic, json!([{"type": "dangerous_tool_use"}]), &["dangerous-tool-use-2026-09-03"])]
    #[case::vertex_ai(BetaProvider::VertexAi, json!([{"type": "dangerous_tool_use"}]), &["dangerous-tool-use-2026-09-03"])]
    #[case::empty_list(BetaProvider::Anthropic, json!([]), &["dangerous-tool-use-2026-09-03"])]
    #[case::not_a_list(BetaProvider::Anthropic, json!(1), &["dangerous-tool-use-2026-09-03"])]
    #[case::null(BetaProvider::Anthropic, Value::Null, &[])]
    #[case::bedrock_converse_has_a_null_cell(BetaProvider::BedrockConverse, json!([{"type": "dangerous_tool_use"}]), &[])]
    fn safeguards_add_the_dangerous_tool_use_beta_where_the_beta_map_has_a_cell(
        #[case] provider: BetaProvider,
        #[case] safeguards: Value,
        #[case] expected: &[&str],
    ) {
        assert_eq!(
            provider_feature_betas(&request(json!({"safeguards": safeguards})), provider),
            betas(expected)
        );
    }

    #[rstest]
    fn hosts_without_a_beta_map_column_get_safeguards_without_a_derived_beta() {
        let client = headers(&[("anthropic-beta", "claude-code-20250219")]);
        assert_eq!(
            update_headers_with_anthropic_beta(
                client.clone(),
                &request(json!({"safeguards": [{"type": "dangerous_tool_use"}]}))
            ),
            client
        );
    }

    #[rstest]
    #[case::no_betas(&[("x-api-key", "k"), ("anthropic-version", "2023-06-01")], json!({}), &[("x-api-key", "k"), ("anthropic-version", "2023-06-01")])]
    #[case::blank_beta_header(&[("Anthropic-Beta", " , "), ("x-api-key", "k")], json!({}), &[("Anthropic-Beta", " , "), ("x-api-key", "k")])]
    #[case::feature_beta_is_appended(
        &[("x-api-key", "k")],
        json!({"speed": "fast"}),
        &[("x-api-key", "k"), ("anthropic-beta", "fast-mode-2026-02-01")],
    )]
    #[case::existing_betas_are_normalized_without_features(
        &[("Anthropic-Beta", "web-search-2025-03-05, interleaved-thinking-2025-05-14 ,web-search-2025-03-05"), ("x-api-key", "k")],
        json!({}),
        &[("x-api-key", "k"), ("anthropic-beta", "interleaved-thinking-2025-05-14,web-search-2025-03-05")],
    )]
    #[case::existing_advisor_beta_is_kept_without_an_advisor_tool(
        &[("anthropic-beta", "advisor-tool-2026-03-01")],
        json!({"tools": []}),
        &[("anthropic-beta", "advisor-tool-2026-03-01")],
    )]
    #[case::feature_already_sent_is_not_duplicated(
        &[("anthropic-beta", "fast-mode-2026-02-01")],
        json!({"speed": "fast"}),
        &[("anthropic-beta", "fast-mode-2026-02-01")],
    )]
    #[case::differently_cased_beta_header_is_replaced_by_one_sorted_header(
        &[("Anthropic-Beta", "interleaved-thinking-2025-05-14")],
        json!({"messages": [{"role": "system", "content": "env", "output_config": {"effort": "low"}}]}),
        &[("anthropic-beta", "interleaved-thinking-2025-05-14,per-turn-control-2026-07-01")],
    )]
    #[case::every_beta_header_casing_is_unioned_into_one_header(
        &[("anthropic-beta", "interleaved-thinking-2025-05-14"), ("Anthropic-Beta", "web-search-2025-03-05")],
        json!({"speed": "fast"}),
        &[("anthropic-beta", "fast-mode-2026-02-01,interleaved-thinking-2025-05-14,web-search-2025-03-05")],
    )]
    #[case::unknown_client_betas_survive_alongside_the_added_one(
        &[("anthropic-beta", "claude-code-20250219,interleaved-thinking-2025-05-14,context-management-2025-06-27,per-turn-control-2026-07-01,effort-2025-11-24")],
        json!({"messages": [{"role": "user", "content": "hi", "output_config": {"effort": "low"}}]}),
        &[("anthropic-beta", "claude-code-20250219,context-management-2025-06-27,effort-2025-11-24,interleaved-thinking-2025-05-14,per-turn-control-2026-07-01")],
    )]
    #[case::safeguards_add_the_dangerous_tool_use_beta_to_the_client_betas(
        &[("anthropic-beta", "claude-code-20250219,interleaved-thinking-2025-05-14")],
        json!({"safeguards": [{"type": "dangerous_tool_use"}]}),
        &[("anthropic-beta", "claude-code-20250219,dangerous-tool-use-2026-09-03,interleaved-thinking-2025-05-14")],
    )]
    fn request_headers_merge_the_feature_betas(
        #[case] input: &[(&str, &str)],
        #[case] fields: Value,
        #[case] expected: &[(&str, &str)],
    ) {
        assert_eq!(
            ANTHROPIC_MESSAGES_CONFIG.request_headers(headers(input), &request(fields)),
            headers(expected)
        );
    }

    #[test]
    fn every_feature_merges_with_the_oauth_beta_sorted() {
        let environment = validated(&[], Some(OAUTH_TOKEN), &[]).unwrap();
        let all_features = request(json!({
            "compaction": {"enabled": true},
            "output_format": {"type": "json_schema"},
            "speed": "fast",
            "tools": [{"type": "advisor_20260301"}, {"type": "tool_search_tool_bm25_20251119"}],
            "context_management": {"edits": [{"type": "compact_20260112"}, {"type": "clear_thinking_20251015"}]},
            "messages": [{"role": "user", "content": "hi", "output_config": {"effort": "low"}}],
        }));
        assert_eq!(
            ANTHROPIC_MESSAGES_CONFIG.request_headers(environment.headers, &all_features),
            headers(&[
                BROWSER_ACCESS,
                (
                    "anthropic-beta",
                    "advanced-tool-use-2025-11-20,advisor-tool-2026-03-01,compact-2026-01-12,compact-2026-09-04,context-management-2025-06-27,fast-mode-2026-02-01,oauth-2025-04-20,per-turn-control-2026-07-01,structured-outputs-2025-11-13"
                ),
            ])
        );
        assert_eq!(
            credential(&environment.auth),
            Some(("Authorization", OAUTH_TOKEN))
        );
    }

    #[test]
    fn default_headers_match_anthropic() {
        assert_eq!(
            ANTHROPIC_MESSAGES_CONFIG.default_headers(),
            &[
                ("anthropic-version", "2023-06-01"),
                ("content-type", "application/json"),
            ]
        );
    }

    #[test]
    fn secret_names_cover_every_credential_and_base_lookup() {
        let requested = std::cell::RefCell::new(Vec::<String>::new());
        let record = |name: &str| -> Option<String> {
            requested.borrow_mut().push(name.to_string());
            None
        };
        let _ = ANTHROPIC_MESSAGES_CONFIG.validate_environment(
            Vec::new(),
            None,
            "claude",
            &LitellmParams::default(),
            &record,
        );
        let _ = ANTHROPIC_MESSAGES_CONFIG.get_complete_url(
            None,
            "claude",
            &LitellmParams::default(),
            false,
            &record,
        );
        let requested = requested.into_inner();
        assert!(!requested.is_empty());
        let undeclared: Vec<&String> = requested
            .iter()
            .filter(|name| {
                !ANTHROPIC_MESSAGES_CONFIG
                    .secret_names()
                    .contains(&name.as_str())
            })
            .collect();
        assert_eq!(undeclared, Vec::<&String>::new());
    }

    #[rstest]
    #[case::rejected_id(
        400,
        "messages.1.content.0.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'",
        Some("functions_Bash_0")
    )]
    #[case::server_error(
        500,
        "messages.1.content.0.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'",
        None
    )]
    #[case::other_rejection(400, "messages.0.content: Field required", None)]
    fn a_rejected_tool_use_id_is_retried_with_renamed_ids(
        #[case] status: u16,
        #[case] error_text: &str,
        #[case] retried_id: Option<&str>,
    ) {
        let request_body = body(json!({"stream": true, "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {}}]}
        ]}));

        let retried =
            ANTHROPIC_MESSAGES_CONFIG.retry_after_http_error(status, error_text, &request_body);

        assert_eq!(
            retried,
            retried_id.map(|id| merged(
                request_body.clone(),
                json!({"messages": [
                    {"role": "assistant", "content": [{"type": "tool_use", "id": id, "name": "Bash", "input": {}}]}
                ]})
            ))
        );
    }
}
