use litellm_auth::{CredentialPlacement, ParamKind, ParamSpec};
use litellm_env::resolve_non_empty;
use litellm_host::interceptors::RetriedRequest;
use litellm_http::request::without_headers;
use litellm_llms_types::{
    formats::messages::{
        DisabledThinking, EffortLevel, MessagesOptionalParams, MessagesRequest, MessagesResponse,
        OutputConfig, ThinkingConfig,
    },
    providers::anthropic::DEFAULT_HEADERS,
    recognized::Recognized,
};
use litellm_router_types::LitellmParams;
use litellm_secret_value::SecretValue;
use serde_json::{Map, Value};

use crate::{
    Error,
    anthropic::{
        common_utils::strip_billing_metadata_from_system,
        messages::{
            handler::shape_anthropic_messages_request,
            transformation::{
                ANTHROPIC_MESSAGES_CONFIG, retry_anthropic_messages_after_http_error,
                transform_messages_request,
            },
        },
    },
    base_llm::{
        auth::{AuthScheme, Headers, ValidatedEnvironment},
        base_model_iterator::ByteStream,
        messages::{
            context::{MessagesModelCapabilities, MessagesShapeOptions, MessagesTransformContext},
            streaming::{FrameStream, StreamDecoder},
            tools::ToolCustomField,
            transformation::{MessagesAuth, MessagesDialect, MessagesEndpoint, MessagesReply},
        },
        sse,
    },
    openai_like::messages::transformation::portable_cache_control,
};

const PROVIDER: &str = "BigModel";
const API_KEY_ENV: &str = "BIGMODEL_API_KEY";
const API_BASE_ENV: &str = "BIGMODEL_API_BASE";
const DEFAULT_BASE: &str = "https://open.bigmodel.cn";
const MESSAGES_API_PATH: &str = "/api/anthropic/v1/messages";
const REPLACED_HEADERS: [&str; 4] = [
    "x-api-key",
    "authorization",
    "anthropic-version",
    "content-type",
];

static API_KEY: ParamSpec = ParamSpec {
    setting: "API key",
    kind: ParamKind::Credential,
    wire: &["api_key"],
    module_global: None,
    env: &[API_KEY_ENV],
};

/// The API paths a base may already end in, replaced by the Messages path. A longer path comes
/// before the paths it ends in.
const API_PATHS: [&str; 10] = [
    "/api/coding/paas/v4/chat/completions",
    "/api/coding/paas/v4",
    "/api/paas/v4/chat/completions",
    MESSAGES_API_PATH,
    "/api/anthropic/v1",
    "/api/v1/responses",
    "/api/paas/v4",
    "/api/anthropic",
    "/api/v1",
    "/api",
];

/// BigModel's Anthropic-compatible Messages API: the Anthropic payload shaping, a key in
/// `x-api-key`, and GLM models that read the effort and temperature params themselves.
pub struct BigModelMessagesConfig;

pub const BIGMODEL_MESSAGES_CONFIG: BigModelMessagesConfig = BigModelMessagesConfig;

impl MessagesEndpoint for BigModelMessagesConfig {
    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        _model: &str,
        _params: &LitellmParams,
        _stream: bool,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error> {
        let base = resolve_non_empty(api_base, env, &[API_BASE_ENV])
            .unwrap_or_else(|| DEFAULT_BASE.into());
        Ok(complete_bigmodel_url(&base))
    }

    fn checks_claude_signatures(
        &self,
        _api_base: Option<&str>,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        false
    }
}

impl MessagesAuth for BigModelMessagesConfig {
    fn secret_names(&self) -> &'static [&'static str] {
        &[API_KEY_ENV, API_BASE_ENV]
    }

    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        _model: &str,
        _optional_params: &MessagesOptionalParams,
        _params: &LitellmParams,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let key = resolve_non_empty(api_key, env, API_KEY.env)
            .ok_or_else(|| Error::Auth(API_KEY.missing(PROVIDER)))?;
        Ok(ValidatedEnvironment {
            headers: without_headers(headers, &REPLACED_HEADERS),
            auth: AuthScheme::Credential {
                placement: CredentialPlacement::Header("x-api-key"),
                secret: SecretValue::new(key),
            },
        })
    }
}

impl MessagesDialect for BigModelMessagesConfig {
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
        let request = transform_messages_request(
            with_lowest_effort_for_disabled_thinking(request, &context.thinking.capabilities),
            &context.keeping_effort_params(),
        )?;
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

    fn wire_body(&self, body: Value) -> Value {
        portable_cache_control(body)
    }
}

impl MessagesReply for BigModelMessagesConfig {
    fn transform_anthropic_messages_response(
        &self,
        _model: &str,
        response: MessagesResponse,
    ) -> Result<MessagesResponse, Error> {
        Ok(MessagesResponse {
            usage: response.usage.map(with_web_fetch_count),
            ..response
        })
    }

    fn transform_unchecked_response(
        &self,
        body: Map<String, Value>,
    ) -> Result<Map<String, Value>, Error> {
        Ok(with_usage_web_fetch_count(body))
    }

    fn stream_rewriter(&self) -> Option<StreamDecoder> {
        Some(with_web_fetch_counts)
    }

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

fn complete_bigmodel_url(base: &str) -> String {
    let path_end = base.find(['?', '#']).unwrap_or(base.len());
    let (address, query) = base.split_at(path_end);
    let authority_start = address.find("://").map_or(0, |scheme| scheme + 3);
    let path_start = address[authority_start..]
        .find('/')
        .map_or(address.len(), |slash| authority_start + slash);
    let (origin, path) = address.split_at(path_start);
    let path = path.trim_end_matches('/');
    let root = API_PATHS
        .iter()
        .find_map(|api_path| path.strip_suffix(api_path))
        .unwrap_or(path);
    format!("{origin}{root}{MESSAGES_API_PATH}{query}")
}

/// GLM models that always think reject `thinking: {"type": "disabled"}`, so they are asked to think
/// as little as they can instead. A requested effort still wins.
fn with_lowest_effort_for_disabled_thinking(
    request: MessagesRequest,
    capabilities: &MessagesModelCapabilities,
) -> MessagesRequest {
    let disabled = Recognized::Known(ThinkingConfig::Disabled(DisabledThinking::default()));
    if !capabilities.thinking_always_on || request.params.thinking.as_ref() != Some(&disabled) {
        return request;
    }
    let lowest = request
        .params
        .reasoning_effort
        .is_none()
        .then_some(Recognized::Known(EffortLevel::Low));
    let requested = match request.params.output_config {
        Some(Recognized::Known(config)) => config,
        Some(Recognized::Unrecognized(_)) | None => OutputConfig::default(),
    };
    let output_config = OutputConfig {
        effort: requested.effort.or(lowest),
        ..requested
    };
    MessagesRequest {
        params: MessagesOptionalParams {
            thinking: Some(Recognized::Known(ThinkingConfig::adaptive(None))),
            output_config: (!output_config.is_empty()).then_some(Recognized::Known(output_config)),
            ..request.params
        },
        ..request
    }
}

fn with_web_fetch_count(usage: Value) -> Value {
    let Value::Object(mut usage) = usage else {
        return usage;
    };
    if let Some(Value::Object(server_tools)) = usage.get_mut("server_tool_use") {
        server_tools
            .entry("web_fetch_requests")
            .or_insert(Value::from(0));
    }
    Value::Object(usage)
}

fn with_usage_web_fetch_count(message: Map<String, Value>) -> Map<String, Value> {
    message
        .into_iter()
        .map(|(key, value)| {
            let value = if key == "usage" {
                with_web_fetch_count(value)
            } else {
                value
            };
            (key, value)
        })
        .collect()
}

fn with_web_fetch_counts(bytes: ByteStream, _headers: Vec<(String, String)>) -> FrameStream {
    sse::rewrite_data(bytes, event_with_web_fetch_count)
}

/// The event's data with the web fetch count its usage lacks, or `None` when it lacks none and goes
/// out as BigModel sent it.
fn event_with_web_fetch_count(data: &str) -> Option<String> {
    if !data.contains("server_tool_use") {
        return None;
    }
    let event: Map<String, Value> = serde_json::from_str(data).ok()?;
    let starts_message = event.get("type").and_then(Value::as_str) == Some("message_start")
        && event.get("message").is_some_and(Value::is_object);
    let counted = if starts_message {
        event
            .clone()
            .into_iter()
            .map(|(key, value)| match value {
                Value::Object(message) if key == "message" => {
                    (key, Value::Object(with_usage_web_fetch_count(message)))
                }
                value => (key, value),
            })
            .collect()
    } else {
        with_usage_web_fetch_count(event.clone())
    };
    (counted != event)
        .then(|| serde_json::to_string(&counted).ok())
        .flatten()
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use futures_util::{StreamExt, TryStreamExt, stream};
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn always_thinking() -> MessagesModelCapabilities {
        MessagesModelCapabilities {
            supports_reasoning: true,
            supports_adaptive_thinking: true,
            thinking_always_on: true,
            ..MessagesModelCapabilities::default()
        }
    }

    fn sent(fields: Value, capabilities: MessagesModelCapabilities) -> Value {
        let Value::Object(fields) = fields else {
            panic!("the request fields are an object");
        };
        let body = Value::Object(
            [
                ("model".to_owned(), json!("glm-5.3")),
                (
                    "messages".to_owned(),
                    json!([{"role": "user", "content": "hi"}]),
                ),
                ("max_tokens".to_owned(), json!(2048)),
            ]
            .into_iter()
            .chain(fields)
            .collect(),
        );
        let request = BIGMODEL_MESSAGES_CONFIG
            .transform_anthropic_messages_request(
                serde_json::from_value(body).unwrap(),
                &MessagesTransformContext::with_lookup(capabilities, false, &no_env),
            )
            .unwrap();
        BIGMODEL_MESSAGES_CONFIG.wire_body(serde_json::to_value(request).unwrap())
    }

    #[rstest]
    #[case::root("https://proxy.test", "https://proxy.test/api/anthropic/v1/messages")]
    #[case::root_slash("https://proxy.test/", "https://proxy.test/api/anthropic/v1/messages")]
    #[case::chat(
        "https://proxy.test/api/paas/v4",
        "https://proxy.test/api/anthropic/v1/messages"
    )]
    #[case::chat_endpoint(
        "https://proxy.test/api/paas/v4/chat/completions",
        "https://proxy.test/api/anthropic/v1/messages"
    )]
    #[case::coding(
        "https://proxy.test/api/coding/paas/v4/",
        "https://proxy.test/api/anthropic/v1/messages"
    )]
    #[case::responses(
        "https://proxy.test/api/v1/responses",
        "https://proxy.test/api/anthropic/v1/messages"
    )]
    #[case::anthropic(
        "https://proxy.test/api/anthropic",
        "https://proxy.test/api/anthropic/v1/messages"
    )]
    #[case::full_endpoint(
        "https://proxy.test/api/anthropic/v1/messages/",
        "https://proxy.test/api/anthropic/v1/messages"
    )]
    #[case::prefixed_with_a_query(
        "https://proxy.test/glm/api/v1?tenant=a/b",
        "https://proxy.test/glm/api/anthropic/v1/messages?tenant=a/b"
    )]
    #[case::unknown_path(
        "https://proxy.test/glm",
        "https://proxy.test/glm/api/anthropic/v1/messages"
    )]
    #[case::host_named_like_a_path("http://api", "http://api/api/anthropic/v1/messages")]
    fn any_bigmodel_base_reaches_the_messages_path(#[case] base: &str, #[case] expected: &str) {
        assert_eq!(
            BIGMODEL_MESSAGES_CONFIG.get_complete_url(
                Some(base),
                "glm-5.3",
                &Default::default(),
                false,
                &no_env,
            ),
            Ok(expected.into())
        );
    }

    #[rstest]
    #[case::default(None, None, DEFAULT_BASE)]
    #[case::environment(None, Some("https://env.test"), "https://env.test")]
    #[case::explicit(
        Some("https://explicit.test"),
        Some("https://env.test"),
        "https://explicit.test"
    )]
    fn base_precedence(
        #[case] base: Option<&str>,
        #[case] env_base: Option<&str>,
        #[case] expected: &str,
    ) {
        let env = |name: &str| env_base.filter(|_| name == API_BASE_ENV).map(str::to_owned);
        assert_eq!(
            BIGMODEL_MESSAGES_CONFIG.get_complete_url(
                base,
                "glm-5.3",
                &Default::default(),
                false,
                &env,
            ),
            Ok(format!("{expected}{MESSAGES_API_PATH}"))
        );
    }

    #[rstest]
    #[case::explicit(Some("explicit"), Some("environment"), "explicit")]
    #[case::environment(None, Some("environment"), "environment")]
    fn the_bigmodel_key_replaces_the_callers_credentials_and_version(
        #[case] key: Option<&str>,
        #[case] env_key: Option<&str>,
        #[case] expected: &str,
    ) {
        let env = |name: &str| env_key.filter(|_| name == API_KEY_ENV).map(str::to_owned);
        let headers = [
            ("X-Api-Key", "caller"),
            ("Authorization", "caller"),
            ("anthropic-version", "2099-01-01"),
            ("anthropic-beta", "caller-beta"),
        ];
        let validated = BIGMODEL_MESSAGES_CONFIG
            .validate_environment(
                headers
                    .map(|(name, value)| (name.to_owned(), value.to_owned()))
                    .into(),
                key,
                "glm-5.3",
                &MessagesOptionalParams::default(),
                &Default::default(),
                &env,
            )
            .unwrap();
        assert_eq!(
            validated.headers,
            vec![("anthropic-beta".to_owned(), "caller-beta".to_owned())]
        );
        assert!(matches!(
            validated.auth,
            AuthScheme::Credential {
                placement: CredentialPlacement::Header("x-api-key"),
                secret,
            } if secret.expose() == expected
        ));
    }

    #[test]
    fn a_forwarded_credential_does_not_stand_in_for_the_bigmodel_key() {
        let refused = BIGMODEL_MESSAGES_CONFIG.validate_environment(
            vec![("x-api-key".into(), "caller".into())],
            None,
            "glm-5.3",
            &MessagesOptionalParams::default(),
            &Default::default(),
            &no_env,
        );
        assert!(matches!(refused, Err(error) if error.is_missing_credential()));
    }

    #[rstest]
    #[case::reasoning_effort(json!({"reasoning_effort": "high"}))]
    #[case::adaptive_effort(json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}))]
    #[case::temperature_next_to_thinking(
        json!({"thinking": {"type": "enabled", "budget_tokens": 1024}, "temperature": 0.2})
    )]
    #[case::disabled_thinking(json!({"thinking": {"type": "disabled"}}))]
    fn reasoning_and_sampling_params_are_sent_as_given(#[case] fields: Value) {
        let body = sent(fields.clone(), MessagesModelCapabilities::default());
        let kept: Map<String, Value> = body
            .as_object()
            .unwrap()
            .iter()
            .filter(|(name, _)| fields.get(name.as_str()).is_some())
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect();
        assert_eq!(Value::Object(kept), fields);
    }

    #[rstest]
    #[case::alone(json!({}), json!({"effort": "low"}))]
    #[case::requested_effort(
        json!({"output_config": {"effort": "high"}}),
        json!({"effort": "high"})
    )]
    #[case::output_format(
        json!({"output_config": {"format": {"type": "json_schema"}}}),
        json!({"effort": "low", "format": {"type": "json_schema"}})
    )]
    #[case::reasoning_effort(json!({"reasoning_effort": "high"}), Value::Null)]
    fn an_always_thinking_model_thinks_least_when_thinking_is_disabled(
        #[case] mut fields: Value,
        #[case] output_config: Value,
    ) {
        fields["thinking"] = json!({"type": "disabled"});
        let body = sent(fields, always_thinking());
        assert_eq!(body["thinking"], json!({"type": "adaptive"}));
        assert_eq!(body["output_config"], output_config);
    }

    #[test]
    fn cache_hints_are_portable_and_billing_blocks_are_stripped() {
        let body = sent(
            json!({"system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=1"},
                {"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
            ]}),
            MessagesModelCapabilities::default(),
        );
        assert_eq!(
            body["system"],
            json!([{"type": "text", "text": "be terse", "cache_control": {"type": "ephemeral"}}])
        );
    }

    #[rstest]
    #[case::missing(
        json!({"input_tokens": 1, "server_tool_use": {"web_search_requests": 2}}),
        json!({"input_tokens": 1, "server_tool_use": {"web_fetch_requests": 0, "web_search_requests": 2}})
    )]
    #[case::present(
        json!({"server_tool_use": {"web_fetch_requests": 3}}),
        json!({"server_tool_use": {"web_fetch_requests": 3}})
    )]
    #[case::no_server_tools(json!({"input_tokens": 1}), json!({"input_tokens": 1}))]
    #[case::null_server_tools(json!({"server_tool_use": null}), json!({"server_tool_use": null}))]
    fn usage_names_the_web_fetch_count(#[case] usage: Value, #[case] expected: Value) {
        let response: MessagesResponse = serde_json::from_value(json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "glm-5.3",
            "content": [], "stop_reason": "end_turn", "stop_sequence": null, "usage": usage
        }))
        .unwrap();
        let answered = BIGMODEL_MESSAGES_CONFIG
            .transform_anthropic_messages_response("glm-5.3", response)
            .unwrap();
        assert_eq!(answered.usage, Some(expected));
    }

    #[rstest]
    #[case::message_start(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"server_tool_use\":{}}}}\n\n",
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"server_tool_use\":{\"web_fetch_requests\":0}}}}\n\n"
    )]
    #[case::message_delta(
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"server_tool_use\":{}}}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"server_tool_use\":{\"web_fetch_requests\":0}}}\n\n"
    )]
    #[case::counted(
        "data: {\"type\": \"message_delta\", \"usage\": {\"server_tool_use\": {\"web_fetch_requests\": 1}}}\n\n",
        "data: {\"type\": \"message_delta\", \"usage\": {\"server_tool_use\": {\"web_fetch_requests\": 1}}}\n\n"
    )]
    #[case::text_naming_the_field(
        "data: {\"type\": \"content_block_delta\", \"delta\": {\"text\": \"server_tool_use\"}}\n\n",
        "data: {\"type\": \"content_block_delta\", \"delta\": {\"text\": \"server_tool_use\"}}\n\n"
    )]
    #[case::not_json("data: server_tool_use\n\n", "data: server_tool_use\n\n")]
    #[tokio::test]
    async fn streamed_usage_names_the_web_fetch_count(
        #[case] upstream: &'static str,
        #[case] expected: &str,
    ) {
        let (head, tail) = upstream.split_at(upstream.len() / 2);
        let chunks =
            stream::iter([head, tail].map(|chunk| Ok(Bytes::from_static(chunk.as_bytes()))));
        let decode = BIGMODEL_MESSAGES_CONFIG.stream_rewriter().unwrap();
        let relayed: Vec<Bytes> = decode(chunks.boxed(), Vec::new())
            .try_collect()
            .await
            .unwrap();
        assert_eq!(relayed.concat(), expected.as_bytes());
    }
}
