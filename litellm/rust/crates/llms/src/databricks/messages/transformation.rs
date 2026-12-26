//! Claude on Databricks through the workspace's own Anthropic Messages route.

use litellm_auth::{ParamKind, ParamSpec, client_credentials::ClientCredentials};
use litellm_env::resolve_non_empty;
use litellm_host::interceptors::RetriedRequest;
use litellm_http::request::{with_header, without_headers};
use litellm_llms_types::{
    formats::messages::{MessagesOptionalParams, MessagesRequest, MessagesTool},
    providers::anthropic::{
        AnthropicBeta, BETA_HEADER, BetaProvider, BetaSet, DEFAULT_HEADERS, VERSION_HEADER,
    },
    recognized::Recognized,
};
use litellm_python_compat::{
    json::{dumps_compact, from_json},
    urllib::urlsplit,
};
use litellm_router_types::LitellmParams;
use litellm_secret_value::SecretValue;
use serde_json::{Map, Value};

use crate::{
    Error,
    anthropic::{
        beta_gated_fields::strip_beta_gated_request,
        beta_headers::BetaPolicy,
        common_utils::existing_betas,
        messages::{
            handler::shape_anthropic_messages_request,
            transformation::{
                ANTHROPIC_MESSAGES_CONFIG, retry_anthropic_messages_after_http_error,
                transform_messages_request, update_headers_with_safeguards_beta,
            },
        },
    },
    base_llm::{
        auth::{AuthScheme, Headers, HostLogin, LoggedIn, ValidatedEnvironment},
        messages::{
            context::{MessagesShapeOptions, MessagesTransformContext},
            normalization::{normalize_system_role_messages, strip_cache_control_scope},
            streaming::{ByteStream, FrameStream, StreamDecoder},
            tools::ToolCustomField,
            transformation::{MessagesAuth, MessagesDialect, MessagesEndpoint, MessagesReply},
        },
        sse::rewrite_data,
    },
};

const PROVIDER: &str = "Databricks";
const HOST_LOGIN_PROVIDER: &str = "databricks";
const API_KEY_ENV: &str = "DATABRICKS_API_KEY";
const API_BASE_ENV: &str = "DATABRICKS_API_BASE";
const CLIENT_ID_ENV: &str = "DATABRICKS_CLIENT_ID";
const CLIENT_SECRET_ENV: &str = "DATABRICKS_CLIENT_SECRET";
const TOKEN_PATH: &str = "/oidc/v1/token";
const TOKEN_SCOPE: &str = "all-apis";
const SERVING_ENDPOINTS_PATH: &str = "/serving-endpoints/anthropic/v1/messages";
const AI_GATEWAY_PATH: &str = "/ai-gateway/anthropic/v1/messages";
const WORKSPACE_ROUTES: [&str; 6] = [
    "/serving-endpoints",
    "/serving-endpoints/anthropic",
    SERVING_ENDPOINTS_PATH,
    "/ai-gateway/mlflow/v1",
    "/ai-gateway/anthropic",
    AI_GATEWAY_PATH,
];
const NATIVE_MODEL_PREFIXES: [&str; 2] = ["databricks-claude-", "system.ai.claude-"];
const CONTENT_TYPE: &str = "content-type";
const USER_AGENT: &str = "User-Agent";
const UNSUPPORTED_SERVER_TOOLS: [&str; 3] = ["web_search_", "web_fetch_", "code_execution_"];
const INVOCATION_METRICS: &str = "amazon-bedrock-invocationMetrics";

/// The `User-Agent` the host built for the call, which names LiteLLM's version and the caller's
/// partner product.
pub const USER_AGENT_PARAM: &str = "user_agent";

static API_KEY: ParamSpec = ParamSpec {
    setting: "API key",
    kind: ParamKind::Credential,
    wire: &["api_key"],
    module_global: Some("databricks_key"),
    env: &[API_KEY_ENV],
};

pub struct DatabricksMessagesConfig;

pub const DATABRICKS_MESSAGES_CONFIG: DatabricksMessagesConfig = DatabricksMessagesConfig;

impl MessagesEndpoint for DatabricksMessagesConfig {
    fn select_endpoint(
        &self,
        params: LitellmParams,
        _model: &str,
        logged_in: LoggedIn,
        _supported_regions: &[String],
        _env: &dyn Fn(&str) -> Option<String>,
    ) -> LitellmParams {
        LitellmParams {
            api_base: workspace_base(&params, &process_env).or(logged_in.api_base),
            ..params
        }
    }

    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        model: &str,
        params: &LitellmParams,
        _stream: bool,
        _env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error> {
        let base = api_base
            .filter(|base| !base.is_empty())
            .map(str::to_owned)
            .or_else(|| workspace_base(params, &process_env))
            .ok_or(Error::Auth(litellm_auth::Error::MissingApiBase {
                provider: PROVIDER,
                guidance: "Set `api_base` or the DATABRICKS_API_BASE environment variable",
            }))?;
        let path = match uses_ai_gateway(model) {
            true => AI_GATEWAY_PATH,
            false => SERVING_ENDPOINTS_PATH,
        };
        Ok(format!("{}{path}", workspace_root(&base)))
    }
}

impl MessagesAuth for DatabricksMessagesConfig {
    fn secret_names(&self) -> &'static [&'static str] {
        &[API_KEY_ENV]
    }

    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        model: &str,
        _optional_params: &MessagesOptionalParams,
        params: &LitellmParams,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let key = resolve_non_empty(api_key, env, &[API_KEY_ENV]).map(SecretValue::new);
        Ok(databricks_environment(
            headers,
            model,
            key,
            params,
            &process_env,
        ))
    }
}

impl MessagesDialect for DatabricksMessagesConfig {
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
        let request = without_container(request);
        let request = match context.drops_unsupported_params {
            true => without_unsupported_server_tools(request),
            false => request,
        };
        transform_messages_request(request, context)
    }

    fn default_headers(&self) -> &'static [(&'static str, &'static str)] {
        DEFAULT_HEADERS
    }

    fn request_headers(&self, headers: Headers, request: &MessagesRequest) -> Headers {
        update_headers_with_safeguards_beta(headers, request, BetaProvider::Anthropic)
    }

    fn finalize_request(
        &self,
        request: MessagesRequest,
        headers: Headers,
        context: &MessagesTransformContext,
    ) -> Result<(MessagesRequest, Headers), Error> {
        let capabilities = &context.thinking.capabilities;
        let headers =
            match context.drops_unsupported_params && !capabilities.supports_server_side_fallback {
                true => without_server_side_fallback(headers, &request.model),
                false => headers,
            };
        let model_betas: BetaSet = match capabilities.supports_per_turn_effort {
            true => [
                AnthropicBeta::PerTurnControl20260701,
                AnthropicBeta::MidConversationOutputConfig20260701,
            ]
            .into_iter()
            .collect(),
            false => BetaSet::default(),
        };
        let headers =
            BetaPolicy::Filter(BetaProvider::Databricks).apply_keeping(headers, &model_betas);
        let request = strip_beta_gated_request(
            request,
            &existing_betas(&headers),
            context.drops_unsupported_params,
            capabilities.supports_per_turn_effort,
            BetaProvider::Databricks,
        );
        let request = normalize_system_role_messages(
            request,
            capabilities.supports_mid_conversation_system,
            context.drops_unsupported_params,
            BetaProvider::Databricks,
        );
        Ok((strip_cache_control_scope(request), headers))
    }
}

impl MessagesReply for DatabricksMessagesConfig {
    fn stream_rewriter(&self) -> Option<StreamDecoder> {
        Some(without_invocation_metrics)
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

fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Python's `databricks_validate_environment`, whose headers are a dict keyed by exact name, so a
/// caller's `authorization` or `user-agent` in another casing is joined with its own.
fn databricks_environment(
    headers: Headers,
    model: &str,
    key: Option<SecretValue>,
    params: &LitellmParams,
    env: &dyn Fn(&str) -> Option<String>,
) -> ValidatedEnvironment {
    let setting = |name: &str| resolve_non_empty(None, env, &[name]);
    let client = setting(CLIENT_ID_ENV).zip(setting(CLIENT_SECRET_ENV));
    let base = workspace_base(params, env);
    let anonymous = headers.iter().all(|(name, _)| is_anthropic_header(name));
    let headers = match (&base, &client) {
        (Some(_), Some(_)) => without_headers(headers, &[CONTENT_TYPE]),
        _ => with_one_content_type(headers),
    };
    let auth = match (key, base, client) {
        (Some(secret), Some(_), _) => AuthScheme::AzureAdTokenValue { secret },
        (None, Some(base), Some((client_id, client_secret))) => {
            AuthScheme::ClientCredentials(Box::new(ClientCredentials {
                token_url: format!("{}{TOKEN_PATH}", origin(&base)),
                client_id,
                client_secret: SecretValue::new(client_secret),
                scope: TOKEN_SCOPE,
            }))
        }
        (None, Some(_), None) if !anonymous => AuthScheme::Forwarded,
        (key, api_base, _) => AuthScheme::HostLogin(Box::new(HostLogin {
            provider: HOST_LOGIN_PROVIDER,
            model: model.to_owned(),
            key,
            api_base,
            unhosted: API_KEY.missing(PROVIDER),
        })),
    };
    ValidatedEnvironment {
        headers: with_user_agent(headers, params),
        auth,
    }
}

fn is_anthropic_header(name: &str) -> bool {
    [VERSION_HEADER, BETA_HEADER]
        .iter()
        .any(|header| name.eq_ignore_ascii_case(header))
}

/// Python rebuilds the headers with every casing of `content-type` under the lowercase name, where
/// the last one wins.
fn with_one_content_type(headers: Headers) -> Headers {
    let content_type = headers
        .iter()
        .rfind(|(name, _)| name.eq_ignore_ascii_case(CONTENT_TYPE))
        .map(|(_, value)| (CONTENT_TYPE.to_owned(), value.clone()));
    without_headers(headers, &[CONTENT_TYPE])
        .into_iter()
        .chain(content_type)
        .collect()
}

fn with_user_agent(headers: Headers, params: &LitellmParams) -> Headers {
    let Some(user_agent) = params.extra.get(USER_AGENT_PARAM).and_then(Value::as_str) else {
        return headers;
    };
    headers
        .into_iter()
        .filter(|(name, _)| name != USER_AGENT)
        .chain([(USER_AGENT.to_owned(), user_agent.to_owned())])
        .collect()
}

fn workspace_base(params: &LitellmParams, env: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    params
        .api_base
        .clone()
        .filter(|base| !base.is_empty())
        .or_else(|| env(API_BASE_ENV).filter(|base| !base.is_empty()))
}

fn workspace_root(base: &str) -> &str {
    let base = base.trim_end_matches('/');
    WORKSPACE_ROUTES
        .iter()
        .find_map(|route| base.strip_suffix(route))
        .unwrap_or(base)
}

fn origin(base: &str) -> String {
    let parts = urlsplit(base);
    format!("{}://{}", parts.scheme, parts.netloc)
}

/// Python's `DatabricksBase.serves_native_anthropic_messages`.
pub fn serves_native_anthropic_messages(model: &str) -> bool {
    let model = model
        .strip_prefix("databricks/")
        .unwrap_or(model)
        .to_lowercase();
    NATIVE_MODEL_PREFIXES
        .iter()
        .any(|prefix| model.starts_with(prefix))
}

fn uses_ai_gateway(model: &str) -> bool {
    model
        .strip_prefix("databricks/")
        .unwrap_or(model)
        .matches('.')
        .count()
        >= 2
}

fn without_container(request: MessagesRequest) -> MessagesRequest {
    if request.params.container.is_none() {
        return request;
    }
    tracing::warn!(
        "Dropping `container` for model={}. The Databricks Anthropic Messages route rejects it, and the chat completions bridge it replaces never forwarded it.",
        request.model
    );
    MessagesRequest {
        params: MessagesOptionalParams {
            container: None,
            ..request.params
        },
        ..request
    }
}

fn without_unsupported_server_tools(request: MessagesRequest) -> MessagesRequest {
    let Some(tools) = request.params.tools else {
        return request;
    };
    let (dropped, kept): (Vec<_>, Vec<_>) = tools.into_iter().partition(is_unsupported_server_tool);
    let forced = request.params.tool_choice.as_ref().and_then(name_of);
    let forces_a_dropped_tool = forced.is_some_and(|forced| {
        dropped
            .iter()
            .any(|tool| raw_tool(tool).as_ref().and_then(name_of) == Some(forced))
    });
    let tool_choice = request
        .params
        .tool_choice
        .filter(|_| !kept.is_empty() && !forces_a_dropped_tool);
    MessagesRequest {
        params: MessagesOptionalParams {
            tools: (!kept.is_empty()).then_some(kept),
            tool_choice,
            ..request.params
        },
        ..request
    }
}

fn raw_tool(tool: &Recognized<MessagesTool>) -> Option<Value> {
    serde_json::to_value(tool).ok()
}

fn name_of(value: &Value) -> Option<&str> {
    value.get("name").and_then(Value::as_str)
}

fn is_unsupported_server_tool(tool: &Recognized<MessagesTool>) -> bool {
    raw_tool(tool)
        .as_ref()
        .and_then(|tool| tool.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| {
            UNSUPPORTED_SERVER_TOOLS
                .iter()
                .any(|prefix| kind.starts_with(prefix))
        })
}

fn without_server_side_fallback(headers: Headers, model: &str) -> Headers {
    let betas = existing_betas(&headers);
    if !betas.contains(&AnthropicBeta::ServerSideFallback20260601) {
        return headers;
    }
    tracing::warn!(
        "Dropping the {} beta for model={model} (drop_params=True): neither its model_info nor the model cost map lists server-side fallback support for it. Set model_info.supports_server_side_fallback: true on a deployment whose model supports it.",
        AnthropicBeta::ServerSideFallback20260601
    );
    let kept: BetaSet = betas
        .into_iter()
        .filter(|beta| *beta != AnthropicBeta::ServerSideFallback20260601)
        .collect();
    if kept.is_empty() {
        return without_headers(headers, &[BETA_HEADER]);
    }
    with_header(headers, BETA_HEADER, kept.to_string())
}

fn without_invocation_metrics(bytes: ByteStream, _headers: Vec<(String, String)>) -> FrameStream {
    rewrite_data(bytes, event_without_invocation_metrics)
}

fn event_without_invocation_metrics(data: &str) -> Option<String> {
    if !data.contains(INVOCATION_METRICS) {
        return None;
    }
    let Value::Object(fields) = serde_json::from_str(data).ok()? else {
        return None;
    };
    let kept: Map<String, Value> = fields
        .into_iter()
        .filter(|(name, _)| name != INVOCATION_METRICS)
        .collect();
    dumps_compact(&from_json(Value::Object(kept))).ok()
}

#[cfg(test)]
mod tests {
    use futures_util::{StreamExt, TryStreamExt, stream};
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::base_llm::messages::context::MessagesModelCapabilities;

    const MODEL: &str = "databricks-claude-opus-5-5";
    const WORKSPACE: &str = "https://workspace.test/serving-endpoints";
    const CLIENT: &[(&str, &str)] = &[(CLIENT_ID_ENV, "client"), (CLIENT_SECRET_ENV, "hidden")];

    fn params(fields: Value) -> LitellmParams {
        let Value::Object(fields) = fields else {
            panic!("params are an object")
        };
        serde_json::from_value(Value::Object(
            [("model".to_owned(), json!(MODEL))]
                .into_iter()
                .chain(fields)
                .collect(),
        ))
        .unwrap()
    }

    fn headers(pairs: &[(&str, &str)]) -> Headers {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn request(fields: Value) -> MessagesRequest {
        let Value::Object(fields) = fields else {
            panic!("the request is an object")
        };
        serde_json::from_value(Value::Object(
            [
                ("model".to_owned(), json!(MODEL)),
                ("max_tokens".to_owned(), json!(16)),
                (
                    "messages".to_owned(),
                    json!([{"role": "user", "content": "hi"}]),
                ),
            ]
            .into_iter()
            .chain(fields)
            .collect(),
        ))
        .unwrap()
    }

    fn validate(
        sent: &[(&str, &str)],
        key: Option<&str>,
        fields: Value,
        set: &[(&str, &str)],
    ) -> ValidatedEnvironment {
        databricks_environment(
            headers(sent),
            MODEL,
            key.map(SecretValue::new),
            &params(fields),
            &|name| {
                set.iter()
                    .find(|(key, _)| *key == name)
                    .map(|(_, value)| (*value).to_owned())
            },
        )
    }

    #[rstest]
    #[case::serving_endpoints("https://w.test/serving-endpoints")]
    #[case::trailing_slash("https://w.test/serving-endpoints/")]
    #[case::anthropic("https://w.test/serving-endpoints/anthropic")]
    #[case::whole_route("https://w.test/serving-endpoints/anthropic/v1/messages")]
    #[case::ai_gateway("https://w.test/ai-gateway/anthropic")]
    #[case::ai_gateway_chat("https://w.test/ai-gateway/mlflow/v1")]
    #[case::ai_gateway_whole_route("https://w.test/ai-gateway/anthropic/v1/messages")]
    #[case::workspace("https://w.test")]
    fn the_model_picks_the_route_of_the_workspace(
        #[case] base: &str,
        #[values(
            (MODEL, SERVING_ENDPOINTS_PATH),
            ("system.ai.claude-opus-5-5", AI_GATEWAY_PATH),
            ("databricks/system.ai.claude-opus-5-5", AI_GATEWAY_PATH)
        )]
        routed: (&str, &str),
    ) {
        let (model, path) = routed;
        assert_eq!(
            DATABRICKS_MESSAGES_CONFIG.get_complete_url(
                Some(base),
                model,
                &LitellmParams::default(),
                false,
                &|_| None,
            ),
            Ok(format!("https://w.test{path}"))
        );
    }

    #[rstest]
    #[case::beside_a_client_login(CLIENT)]
    #[case::alone(&[])]
    fn a_key_is_the_bearer(#[case] set: &[(&str, &str)]) {
        let validated = validate(&[], Some("pat"), json!({"api_base": WORKSPACE}), set);
        assert!(matches!(
            validated.auth,
            AuthScheme::AzureAdTokenValue { secret } if secret.expose() == "pat"
        ));
    }

    #[rstest]
    #[case::of_the_call(json!({"api_base": WORKSPACE}), CLIENT)]
    #[case::of_the_environment(
        json!({}),
        &[CLIENT[0], CLIENT[1], (API_BASE_ENV, WORKSPACE)]
    )]
    fn a_client_asks_its_workspace_for_a_token(
        #[case] fields: Value,
        #[case] set: &[(&str, &str)],
    ) {
        let AuthScheme::ClientCredentials(credentials) = validate(&[], None, fields, set).auth
        else {
            panic!("the client exchanges its secret")
        };
        assert_eq!(
            credentials.token_url,
            "https://workspace.test/oidc/v1/token"
        );
        assert_eq!(credentials.client_id, "client");
        assert_eq!(credentials.client_secret.expose(), "hidden");
        assert_eq!(credentials.scope, "all-apis");
    }

    #[rstest]
    #[case::nothing_configured(None, json!({}), &[], &[])]
    #[case::client_without_a_workspace(None, json!({}), &[], CLIENT)]
    #[case::key_without_a_workspace(Some("pat"), json!({}), &[], &[])]
    #[case::workspace_without_a_key(None, json!({"api_base": WORKSPACE}), &[], &[])]
    #[case::only_anthropic_headers(
        None,
        json!({"api_base": WORKSPACE}),
        &[("Anthropic-Beta", "b"), ("anthropic-version", "v")],
        &[]
    )]
    fn what_the_settings_leave_open_is_left_to_the_databricks_sdk(
        #[case] key: Option<&str>,
        #[case] fields: Value,
        #[case] sent: &[(&str, &str)],
        #[case] set: &[(&str, &str)],
    ) {
        let AuthScheme::HostLogin(login) = validate(sent, key, fields, set).auth else {
            panic!("the host logs in")
        };
        assert_eq!(login.key.as_ref().map(SecretValue::expose), key);
        assert!(login.unhosted.is_missing_credential());
    }

    #[rstest]
    fn a_callers_own_headers_are_sent_without_a_login() {
        let validated = validate(
            &[("x-databricks-token", "caller")],
            None,
            json!({"api_base": WORKSPACE}),
            &[],
        );
        assert!(matches!(validated.auth, AuthScheme::Forwarded));
        assert_eq!(
            validated.headers,
            headers(&[("x-databricks-token", "caller")])
        );
    }

    #[rstest]
    fn headers_keep_one_content_type_and_the_hosts_user_agent() {
        let validated = validate(
            &[
                ("Content-Type", "text/plain"),
                ("User-Agent", "caller"),
                ("content-type", "application/json"),
            ],
            Some("pat"),
            json!({"api_base": WORKSPACE, USER_AGENT_PARAM: "acme_litellm/1"}),
            &[],
        );
        assert_eq!(
            validated.headers,
            headers(&[
                ("content-type", "application/json"),
                ("User-Agent", "acme_litellm/1"),
            ])
        );
    }

    #[rstest]
    fn a_client_credentials_call_sends_its_own_content_type() {
        let validated = validate(
            &[("content-type", "text/plain"), ("x-trace", "1")],
            None,
            json!({"api_base": WORKSPACE}),
            CLIENT,
        );
        assert_eq!(validated.headers, headers(&[("x-trace", "1")]));
    }

    #[rstest]
    fn the_logged_in_workspace_addresses_a_call_without_one() {
        let selected = DATABRICKS_MESSAGES_CONFIG.select_endpoint(
            params(json!({"api_base": WORKSPACE})),
            MODEL,
            LoggedIn {
                api_base: Some("https://sdk.test/serving-endpoints".into()),
                ..LoggedIn::default()
            },
            &[],
            &|_| None,
        );
        assert_eq!(selected.api_base.as_deref(), Some(WORKSPACE));
    }

    fn search() -> Value {
        json!({"type": "web_search_20250305", "name": "web_search"})
    }

    fn own() -> Value {
        json!({"name": "get_weather", "input_schema": {"type": "object"}})
    }

    #[rstest]
    #[case::kept_without_drop_params(
        false,
        json!({"tools": [search(), own()], "tool_choice": {"type": "tool", "name": "web_search"}}),
        json!({"tools": [search(), own()], "tool_choice": {"type": "tool", "name": "web_search"}})
    )]
    #[case::dropped_with_the_choice_that_forces_it(
        true,
        json!({"tools": [search(), own()], "tool_choice": {"type": "tool", "name": "web_search"}}),
        json!({"tools": [own()]})
    )]
    #[case::dropped_beside_another_choice(
        true,
        json!({"tools": [search(), own()], "tool_choice": {"type": "auto"}}),
        json!({"tools": [own()], "tool_choice": {"type": "auto"}})
    )]
    #[case::nothing_left_to_choose(
        true,
        json!({"tools": [search()], "tool_choice": {"type": "auto"}}),
        json!({})
    )]
    #[case::container_always_dropped(false, json!({"container": "c"}), json!({}))]
    fn unsupported_params_are_dropped(
        #[case] drop_params: bool,
        #[case] sent: Value,
        #[case] expected: Value,
    ) {
        let transformed = DATABRICKS_MESSAGES_CONFIG
            .transform_anthropic_messages_request(
                request(sent),
                &MessagesTransformContext {
                    drops_unsupported_params: drop_params,
                    ..MessagesTransformContext::default()
                },
            )
            .unwrap();
        assert_eq!(
            serde_json::to_value(transformed).unwrap(),
            serde_json::to_value(request(expected)).unwrap()
        );
    }

    #[rstest]
    #[case::fallback_kept(false, false, false, Some("server-side-fallback-2026-06-01"))]
    #[case::fallback_dropped(true, false, false, None)]
    #[case::fallback_supported(true, true, false, Some("server-side-fallback-2026-06-01"))]
    #[case::per_turn_effort(
        true,
        false,
        true,
        Some("mid-conversation-output-config-2026-07-01,per-turn-control-2026-07-01")
    )]
    fn the_model_decides_which_betas_are_sent(
        #[case] drops_unsupported_params: bool,
        #[case] supports_server_side_fallback: bool,
        #[case] supports_per_turn_effort: bool,
        #[case] expected: Option<&str>,
    ) {
        let capabilities = MessagesModelCapabilities {
            supports_server_side_fallback,
            supports_per_turn_effort,
            ..MessagesModelCapabilities::default()
        };
        let context = MessagesTransformContext {
            drops_unsupported_params,
            ..MessagesTransformContext::new(capabilities, drops_unsupported_params)
        };
        let (_, sent) = DATABRICKS_MESSAGES_CONFIG
            .finalize_request(
                request(json!({})),
                headers(&[(
                    BETA_HEADER,
                    "mid-conversation-output-config-2026-07-01,per-turn-control-2026-07-01,server-side-fallback-2026-06-01,unknown-beta-2099-01-01",
                )]),
                &context,
            )
            .unwrap();
        assert_eq!(sent.first().map(|(_, value)| value.as_str()), expected);
    }

    #[rstest]
    #[case::whole(1024)]
    #[case::split(7)]
    #[tokio::test]
    async fn a_stream_loses_only_its_invocation_metrics(#[case] size: usize) {
        let kept = "event: content_block_delta\ndata: {\"type\": \"content_block_delta\",  \"index\": 0}\n\n";
        let wire = format!(
            "{kept}event: message_stop\ndata: {{\"type\": \"message_stop\", \"{INVOCATION_METRICS}\": {{\"inputTokenCount\": 1}}}}\n\n"
        );
        let pieces: Vec<_> = wire
            .as_bytes()
            .chunks(size)
            .map(|piece| Ok(bytes::Bytes::copy_from_slice(piece)))
            .collect();
        let relayed = without_invocation_metrics(stream::iter(pieces).boxed(), Vec::new())
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .concat();
        assert_eq!(
            String::from_utf8(relayed).unwrap(),
            format!("{kept}event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n")
        );
    }
}
