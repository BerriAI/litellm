use std::{collections::HashMap, sync::LazyLock};

use litellm_auth::CredentialPlacement;
use litellm_host::interceptors::RetriedRequest;
use litellm_http::request::without_headers;
use litellm_llms_types::{
    formats::messages::{MessagesOptionalParams, MessagesRequest},
    providers::anthropic::{AnthropicBeta, BETA_HEADER, DEFAULT_HEADERS},
};
use litellm_router_types::LitellmParams;
use litellm_secret_value::SecretValue;
use serde_json::{Map, Value};

use crate::{
    Error,
    anthropic::{
        common_utils::{
            existing_betas, has_anthropic_credential, merge_beta_headers,
            strip_billing_metadata_from_system,
        },
        messages::{
            handler::shape_anthropic_messages_request,
            transformation::{
                ANTHROPIC_MESSAGES_CONFIG, replays_unsigned_thinking_at, reshaped_param_betas,
                retry_anthropic_messages_after_http_error, transform_messages_request,
                update_headers_with_anthropic_beta,
            },
        },
    },
    base_llm::{
        auth::{AuthScheme, Headers, ValidatedEnvironment},
        messages::{
            context::{MessagesShapeOptions, MessagesTransformContext},
            tools::ToolCustomField,
            transformation::{MessagesAuth, MessagesDialect, MessagesEndpoint, MessagesReply},
        },
    },
    openai_like::json_loader::{SimpleProviderConfig, providers},
};

const MESSAGES_ENDPOINT: &str = "/v1/messages";

/// The native Messages passthrough of a `providers.json` host that lists `/v1/messages`: the
/// Anthropic payload goes out untranslated to the host's own endpoint with its own bearer key.
pub struct JsonProviderMessagesConfig {
    provider: &'static SimpleProviderConfig,
}

static CONFIGS: LazyLock<HashMap<&'static str, JsonProviderMessagesConfig>> = LazyLock::new(|| {
    providers()
        .filter(|provider| provider.serves_endpoint_for_some_model(MESSAGES_ENDPOINT))
        .map(|provider| (provider.slug(), JsonProviderMessagesConfig { provider }))
        .collect()
});

pub fn json_provider_messages_config(
    slug: &str,
    model: &str,
) -> Option<&'static JsonProviderMessagesConfig> {
    CONFIGS
        .get(slug)
        .filter(|config| config.provider.serves_endpoint(model, MESSAGES_ENDPOINT))
}

impl JsonProviderMessagesConfig {
    fn environment_key(&self, env_lookup: &dyn Fn(&str) -> Option<String>) -> Option<String> {
        self.provider
            .api_key_envs()
            .iter()
            .find_map(|name| non_empty(env_lookup(name)))
    }
}

impl MessagesEndpoint for JsonProviderMessagesConfig {
    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        model: &str,
        _litellm_params: &LitellmParams,
        _stream: bool,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error> {
        let base = non_empty(api_base.map(str::to_owned))
            .or_else(|| non_empty(self.provider.api_base_env().and_then(env_lookup)))
            .unwrap_or_else(|| self.provider.default_base_url(model).to_owned());
        Ok(complete_messages_url(&base))
    }

    fn checks_claude_signatures(
        &self,
        api_base: Option<&str>,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        !api_base.is_some_and(replays_unsigned_thinking_at)
    }
}

impl MessagesAuth for JsonProviderMessagesConfig {
    fn secret_names(&self) -> &'static [&'static str] {
        self.provider.secret_names()
    }

    fn reads_module_api_key(&self) -> bool {
        true
    }

    fn skips_module_api_key(
        &self,
        _litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        self.environment_key(env_lookup).is_some()
    }

    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        _model: &str,
        optional_params: &MessagesOptionalParams,
        _litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let headers = merge_beta_headers(
            with_lowercase_default_names(headers),
            reshaped_param_betas(optional_params),
        );
        if has_anthropic_credential(&headers) {
            return Ok(ValidatedEnvironment {
                headers,
                auth: AuthScheme::Forwarded,
            });
        }
        let key =
            non_empty(api_key.map(str::to_owned)).or_else(|| self.environment_key(env_lookup));
        Ok(ValidatedEnvironment {
            headers,
            auth: key.map_or(AuthScheme::Forwarded, |key| AuthScheme::Credential {
                placement: CredentialPlacement::Bearer,
                secret: SecretValue::new(key),
            }),
        })
    }
}

impl MessagesDialect for JsonProviderMessagesConfig {
    fn filters_beta_headers(&self) -> bool {
        false
    }

    fn shape_request(
        &self,
        request: MessagesRequest,
        options: MessagesShapeOptions,
    ) -> Result<MessagesRequest, Error> {
        shape_anthropic_messages_request(request, options)
    }

    fn without_dropped_thinking(
        &self,
        request: MessagesRequest,
        context: &MessagesTransformContext,
    ) -> MessagesRequest {
        ANTHROPIC_MESSAGES_CONFIG.without_dropped_thinking(request, context)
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
        let request = transform_messages_request(request, context)?;
        Ok(MessagesRequest {
            params: MessagesOptionalParams {
                system: request
                    .params
                    .system
                    .and_then(strip_billing_metadata_from_system),
                ..request.params
            },
            ..request
        })
    }

    fn default_headers(&self) -> &'static [(&'static str, &'static str)] {
        DEFAULT_HEADERS
    }

    fn request_headers(&self, headers: Headers, request: &MessagesRequest) -> Headers {
        update_headers_with_anthropic_beta(headers, request)
    }

    fn finalize_request(
        &self,
        request: MessagesRequest,
        headers: Headers,
        context: &MessagesTransformContext,
    ) -> Result<(MessagesRequest, Headers), Error> {
        Ok(without_unserved_safeguards(request, headers, context))
    }

    fn wire_body(&self, body: Value) -> Value {
        if self.provider.supports_cache_control_ttl() {
            return body;
        }
        portable_cache_control(body)
    }
}

impl MessagesReply for JsonProviderMessagesConfig {
    fn retry_after_http_error(
        &self,
        status: u16,
        error_text: &str,
        request_body: &Value,
        context: &MessagesTransformContext,
    ) -> Option<RetriedRequest> {
        retry_anthropic_messages_after_http_error(status, error_text, request_body, context)
    }
}

fn non_empty(value: Option<String>) -> Option<String> {
    value.filter(|value| !value.is_empty())
}

pub fn complete_messages_url(base: &str) -> String {
    let base = base.trim_end_matches('/');
    if base.ends_with("/v1/messages") {
        return base.into();
    }
    format!("{}/v1/messages", base.strip_suffix("/v1").unwrap_or(base))
}

pub fn portable_cache_control(body: Value) -> Value {
    let Value::Object(fields) = body else {
        return body;
    };
    Value::Object(
        portable_block(fields)
            .into_iter()
            .map(|(key, value)| {
                let value = match key.as_str() {
                    "system" | "tools" => map_blocks(value, portable_value),
                    "messages" => map_blocks(value, portable_message),
                    _ => value,
                };
                (key, value)
            })
            .collect(),
    )
}

fn portable_block(fields: Map<String, Value>) -> Map<String, Value> {
    fields
        .into_iter()
        .filter_map(|(key, value)| {
            if key != "cache_control" {
                return Some((key, value));
            }
            let Value::Object(cache) = value else {
                return None;
            };
            let kind = cache
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("ephemeral");
            Some((key, serde_json::json!({"type": kind})))
        })
        .collect()
}

fn portable_value(value: Value) -> Value {
    match value {
        Value::Object(fields) => Value::Object(portable_block(fields)),
        other => other,
    }
}

fn map_blocks(value: Value, map: fn(Value) -> Value) -> Value {
    match value {
        Value::Array(blocks) => Value::Array(blocks.into_iter().map(map).collect()),
        other => other,
    }
}

fn portable_message(value: Value) -> Value {
    let Value::Object(fields) = value else {
        return value;
    };
    Value::Object(
        fields
            .into_iter()
            .map(|(key, value)| {
                let value = if key == "content" {
                    map_blocks(value, portable_content)
                } else {
                    value
                };
                (key, value)
            })
            .collect(),
    )
}

fn portable_content(value: Value) -> Value {
    let Value::Object(fields) = value else {
        return value;
    };
    let tool_result = fields.get("type").and_then(Value::as_str) == Some("tool_result");
    Value::Object(
        portable_block(fields)
            .into_iter()
            .map(|(key, value)| {
                let value = if tool_result && key == "content" {
                    map_blocks(value, portable_value)
                } else {
                    value
                };
                (key, value)
            })
            .collect(),
    )
}

pub(crate) fn with_lowercase_default_names(headers: Headers) -> Headers {
    headers
        .into_iter()
        .map(|(name, value)| {
            let default = DEFAULT_HEADERS
                .iter()
                .find(|(default, _)| name.eq_ignore_ascii_case(default));
            (
                default.map_or(name, |(default, _)| (*default).to_owned()),
                value,
            )
        })
        .collect()
}

/// Python drops `safeguards` and its beta together for a host that answers none, when the proxy
/// classifies in its place or `drop_params` is set.
pub(crate) fn without_unserved_safeguards(
    request: MessagesRequest,
    headers: Headers,
    context: &MessagesTransformContext,
) -> (MessagesRequest, Headers) {
    if !context.drop_params && !context.proxy_serves_safeguards {
        return (request, headers);
    }
    let betas = existing_betas(&headers)
        .into_iter()
        .filter(|beta| *beta != AnthropicBeta::DangerousToolUse20260903)
        .collect();
    (
        MessagesRequest {
            params: MessagesOptionalParams {
                safeguards: None,
                ..request.params
            },
            ..request
        },
        merge_beta_headers(without_headers(headers, &[BETA_HEADER]), betas),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;
    use serde_json::json;

    const HOST: &str = "aiand";
    const MODEL: &str = "test-model";

    fn config(slug: &str) -> &'static JsonProviderMessagesConfig {
        CONFIGS.get(slug).unwrap()
    }

    fn headers(pairs: &[(&str, &str)]) -> Headers {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn request(fields: Value) -> MessagesRequest {
        let Value::Object(fields) = fields else {
            panic!("the fields are an object");
        };
        let base = json!({"model": MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]});
        serde_json::from_value(Value::Object(
            base.as_object()
                .unwrap()
                .clone()
                .into_iter()
                .chain(fields)
                .collect(),
        ))
        .unwrap()
    }

    #[rstest]
    #[case::listed("aiand", "any-model", true)]
    #[case::listed_model("hostinger_router", "claude-sonnet-5", true)]
    #[case::unlisted_model("hostinger_router", "gpt-5.2", false)]
    #[case::unlisted_host("publicai", "any-model", false)]
    #[case::unknown_host("no-such-host", "any-model", false)]
    fn only_what_the_registry_lists_is_served(
        #[case] slug: &str,
        #[case] model: &str,
        #[case] served: bool,
    ) {
        assert_eq!(json_provider_messages_config(slug, model).is_some(), served);
    }

    #[rstest]
    #[case::call(
        Some("https://call.test/v1/"),
        Some("https://env.test"),
        "https://call.test/v1/messages"
    )]
    #[case::complete(
        Some("https://call.test/v1/messages/"),
        None,
        "https://call.test/v1/messages"
    )]
    #[case::environment(None, Some("https://env.test/x"), "https://env.test/x/v1/messages")]
    #[case::blank_call(Some(""), Some("https://env.test"), "https://env.test/v1/messages")]
    #[case::blank_environment(None, Some(""), "https://api.aiand.com/v1/messages")]
    #[case::default(None, None, "https://api.aiand.com/v1/messages")]
    fn the_base_is_the_calls_then_the_environments_then_the_registrys(
        #[case] api_base: Option<&str>,
        #[case] environment: Option<&str>,
        #[case] expected: &str,
    ) {
        let url = config(HOST).get_complete_url(
            api_base,
            MODEL,
            &LitellmParams::default(),
            false,
            &|name| {
                (name == "AIAND_API_BASE")
                    .then(|| environment.map(str::to_owned))
                    .flatten()
            },
        );
        assert_eq!(url.unwrap(), expected);
    }

    #[rstest]
    #[case::call(Some("call"), &[("PERPLEXITYAI_API_KEY", "first")], Some("call"))]
    #[case::first_key(None, &[("PERPLEXITYAI_API_KEY", "first"), ("PERPLEXITY_API_KEY", "second")], Some("first"))]
    #[case::blank_first_key(Some(""), &[("PERPLEXITYAI_API_KEY", ""), ("PERPLEXITY_API_KEY", "second")], Some("second"))]
    #[case::no_key(None, &[], None)]
    fn the_key_is_the_calls_then_the_first_set_in_the_registrys_order(
        #[case] api_key: Option<&str>,
        #[case] environment: &[(&str, &str)],
        #[case] expected: Option<&str>,
    ) {
        let validated = config("perplexity_orchestrator")
            .validate_environment(
                Vec::new(),
                api_key,
                MODEL,
                &MessagesOptionalParams::default(),
                &LitellmParams::default(),
                &|name| {
                    environment
                        .iter()
                        .find(|(set, _)| *set == name)
                        .map(|(_, value)| (*value).to_owned())
                },
            )
            .unwrap();
        let sent = match &validated.auth {
            AuthScheme::Credential {
                placement: CredentialPlacement::Bearer,
                secret,
            } => Some(secret.expose()),
            AuthScheme::Forwarded => None,
            other => panic!("unexpected {other:?}"),
        };
        assert_eq!(sent, expected);
    }

    #[rstest]
    #[case::authorization("Authorization")]
    #[case::x_api_key("X-Api-Key")]
    fn a_forwarded_credential_goes_out_instead_of_the_key(#[case] name: &str) {
        let forwarded = headers(&[(name, "caller"), ("Anthropic-Version", "2024-01-01")]);
        let validated = config(HOST)
            .validate_environment(
                forwarded,
                Some("key"),
                MODEL,
                &MessagesOptionalParams::default(),
                &LitellmParams::default(),
                &|_| None,
            )
            .unwrap();
        assert!(matches!(validated.auth, AuthScheme::Forwarded));
        assert_eq!(
            validated.headers,
            headers(&[(name, "caller"), ("anthropic-version", "2024-01-01")])
        );
    }

    #[rstest]
    #[case::clear_thinking(json!({"context_management": {"edits": [{"type": "clear_thinking_20251015"}]}}), AnthropicBeta::ContextManagement20250627)]
    #[case::display_updates(json!({"thinking": {"type": "adaptive", "display": "updates"}}), AnthropicBeta::ThinkingDisplayUpdates20260818)]
    #[case::block_binding(json!({"thinking": {"type": "adaptive", "block_binding": "none"}}), AnthropicBeta::ThinkingBindingControls20260801)]
    fn betas_name_the_params_the_caller_sent_even_when_the_transform_drops_them(
        #[case] params: Value,
        #[case] beta: AnthropicBeta,
    ) {
        let validated = config(HOST)
            .validate_environment(
                headers(&[("anthropic-beta", "other-2026-01-01")]),
                Some("key"),
                MODEL,
                &request(params).params,
                &LitellmParams::default(),
                &|_| None,
            )
            .unwrap();
        let betas = existing_betas(&validated.headers);
        assert!(betas.contains(&beta));
        assert_eq!(betas.iter().count(), 2);
    }

    #[rstest]
    #[case::reduced("aiand", json!({"type": "ephemeral"}))]
    #[case::kept_where_the_registry_says_so("perplexity_orchestrator", json!({"type": "ephemeral", "ttl": "1h"}))]
    fn cache_ttls_reach_only_a_host_that_takes_them(#[case] slug: &str, #[case] sent: Value) {
        let body = json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]});
        assert_eq!(
            config(slug).wire_body(body)["system"][0]["cache_control"],
            sent
        );
    }

    #[rstest]
    #[case::kept(MessagesTransformContext::default(), true)]
    #[case::drop_params(MessagesTransformContext { drop_params: true, ..Default::default() }, false)]
    #[case::the_proxy_classifies(MessagesTransformContext { proxy_serves_safeguards: true, ..Default::default() }, false)]
    fn safeguards_and_their_beta_leave_together(
        #[case] context: MessagesTransformContext,
        #[case] kept: bool,
    ) {
        let (sent, headers) = config(HOST)
            .finalize_request(
                request(json!({"safeguards": [{"type": "dangerous_tool_use"}]})),
                headers(&[(
                    "anthropic-beta",
                    "dangerous-tool-use-2026-09-03,other-2026-01-01",
                )]),
                &context,
            )
            .unwrap();
        let betas = existing_betas(&headers);
        assert_eq!(sent.params.safeguards.is_some(), kept);
        assert_eq!(
            betas.contains(&AnthropicBeta::DangerousToolUse20260903),
            kept
        );
        assert_eq!(betas.iter().count(), if kept { 2 } else { 1 });
    }

    #[rstest]
    #[case::claude_code_block(json!([{"type": "text", "text": "x-anthropic-billing-header: cc"}, {"type": "text", "text": "s"}]), Some(json!([{"type": "text", "text": "s"}])))]
    #[case::only_the_block(json!([{"type": "text", "text": "x-anthropic-billing-header: cc"}]), None)]
    fn billing_blocks_never_reach_the_host(#[case] system: Value, #[case] expected: Option<Value>) {
        let sent = config(HOST)
            .transform_anthropic_messages_request(
                request(json!({"system": system})),
                &MessagesTransformContext::default(),
            )
            .unwrap();
        assert_eq!(
            serde_json::to_value(sent).unwrap().get("system").cloned(),
            expected
        );
    }

    #[rstest]
    #[case::own_host(None, true)]
    #[case::unsigned_host(Some("https://api.deepseek.com/anthropic"), false)]
    fn claude_signatures_are_checked_unless_the_base_replays_unsigned_thinking(
        #[case] api_base: Option<&str>,
        #[case] checked: bool,
    ) {
        assert_eq!(
            config(HOST).checks_claude_signatures(api_base, &|_| None),
            checked
        );
    }
}
