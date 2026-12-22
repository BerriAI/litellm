use crate::anthropic::messages::transformation::{
    ANTHROPIC_MESSAGES_CONFIG, retry_anthropic_messages_after_http_error,
};
use litellm_host::interceptors::RetriedRequest;
use serde_json::Value;

use litellm_env::resolve_non_empty;
use litellm_llms_types::{
    formats::messages::{MessagesOptionalParams, MessagesRequest},
    providers::anthropic::{DEFAULT_HEADERS, MESSAGES_PATH},
};
use litellm_router_types::LitellmParams;

use crate::{
    Error,
    anthropic::{
        beta_headers::BetaPolicy,
        common_utils::{ensure_api_route, keyed_environment, strip_billing_metadata_from_system},
        messages::{
            handler::shape_anthropic_messages_request, transformation::transform_messages_request,
        },
    },
    base_llm::{
        auth::{Headers, ValidatedEnvironment},
        messages::{
            context::{MessagesShapeOptions, MessagesTransformContext},
            transformation::{MessagesAuth, MessagesDialect, MessagesEndpoint, MessagesReply},
        },
    },
};

const API_KEY_ENV: &str = "MINIMAX_API_KEY";
const API_BASE_ENV: &str = "MINIMAX_API_BASE";
const DEFAULT_BASE: &str = "https://api.minimax.io/anthropic";

pub struct MinimaxMessagesConfig;
pub const MINIMAX_MESSAGES_CONFIG: MinimaxMessagesConfig = MinimaxMessagesConfig;

impl MessagesEndpoint for MinimaxMessagesConfig {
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
        Ok(ensure_api_route(&base, MESSAGES_PATH))
    }
    fn checks_claude_signatures(
        &self,
        _api_base: Option<&str>,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        false
    }
}

impl MessagesAuth for MinimaxMessagesConfig {
    fn reads_module_api_key(&self) -> bool {
        true
    }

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
        keyed_environment(
            headers,
            resolve_non_empty(api_key, env, &[API_KEY_ENV]),
            litellm_auth::Error::MissingApiKey {
                provider: "MiniMax",
                environment_variable: API_KEY_ENV,
            },
        )
    }

    fn skips_module_api_key(
        &self,
        _params: &LitellmParams,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        resolve_non_empty(None, env, &[API_KEY_ENV]).is_some()
    }
}

impl MessagesDialect for MinimaxMessagesConfig {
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

    fn tool_custom_field(&self, _model: &str) -> crate::base_llm::messages::tools::ToolCustomField {
        crate::base_llm::messages::tools::ToolCustomField::Rewrite {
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

    /// Python filters every beta out, since its beta config lists none for MiniMax.
    fn request_headers(&self, headers: Headers, _request: &MessagesRequest) -> Headers {
        BetaPolicy::Drop.apply(headers)
    }
}

impl MessagesReply for MinimaxMessagesConfig {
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

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::base_llm::auth::AuthScheme;
    use litellm_auth::CredentialPlacement;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    #[rstest]
    #[case::root("https://proxy.test", "https://proxy.test/v1/messages")]
    #[case::root_slash("https://proxy.test/", "https://proxy.test/v1/messages")]
    #[case::full_endpoint("https://proxy.test/v1/messages", "https://proxy.test/v1/messages")]
    #[case::full_endpoint_slash(
        "https://proxy.test/v1/messages/",
        "https://proxy.test/v1/messages"
    )]
    #[case::custom_path(
        "https://proxy.test/anthropic",
        "https://proxy.test/anthropic/v1/messages"
    )]
    #[case::endpoint_with_a_query(
        "https://proxy.test/v1/messages?tenant=a",
        "https://proxy.test/v1/messages?tenant=a"
    )]
    fn endpoint_is_appended_once(#[case] base: &str, #[case] expected: &str) {
        assert_eq!(
            MINIMAX_MESSAGES_CONFIG.get_complete_url(
                Some(base),
                "test-model",
                &Default::default(),
                false,
                &no_env,
            ),
            Ok(expected.into())
        );
    }

    #[rstest]
    #[case::explicit(Some("https://explicit.test"), "https://explicit.test/v1/messages")]
    #[case::environment(None, "https://env.test/v1/messages")]
    #[case::blank_explicit(Some(" "), "https://env.test/v1/messages")]
    fn base_precedence(#[case] base: Option<&str>, #[case] expected: &str) {
        let env =
            |name: &str| (name == API_BASE_ENV).then(|| "https://env.test/v1/messages/".into());
        assert_eq!(
            MINIMAX_MESSAGES_CONFIG.get_complete_url(
                base,
                "test-model",
                &Default::default(),
                false,
                &env,
            ),
            Ok(expected.into())
        );
    }

    #[rstest]
    #[case::explicit(Some("explicit"), Some("environment"), "explicit")]
    #[case::environment(None, Some("environment"), "environment")]
    #[case::blank_explicit(Some(" "), Some("environment"), "environment")]
    #[case::environment_with_a_trailing_newline(None, Some(" environment\n"), "environment")]
    fn key_precedence(
        #[case] key: Option<&str>,
        #[case] env_key: Option<&str>,
        #[case] expected: &str,
    ) {
        let env = |name: &str| {
            (name == API_KEY_ENV)
                .then(|| env_key.map(str::to_owned))
                .flatten()
        };
        let environment = MINIMAX_MESSAGES_CONFIG
            .validate_environment(
                vec![],
                key,
                "test-model",
                &MessagesOptionalParams::default(),
                &Default::default(),
                &env,
            )
            .unwrap();
        assert!(matches!(
            environment.auth,
            AuthScheme::Credential {
                placement: CredentialPlacement::Header("x-api-key"), ref secret
            } if secret.expose() == expected
        ));
    }

    #[rstest]
    #[case::the_environment_has_a_key(Some("environment"), true)]
    #[case::the_environment_key_is_blank(Some(" "), false)]
    #[case::the_environment_has_none(None, false)]
    fn the_module_key_is_read_only_without_an_environment_key(
        #[case] env_key: Option<&str>,
        #[case] skipped: bool,
    ) {
        let env = |name: &str| env_key.filter(|_| name == API_KEY_ENV).map(str::to_owned);
        assert_eq!(
            MINIMAX_MESSAGES_CONFIG.skips_module_api_key(&LitellmParams::default(), &env),
            skipped
        );
    }

    #[rstest]
    #[case::empty_string(serde_json::json!(""), None)]
    #[case::string(serde_json::json!("be terse"), Some(serde_json::json!("be terse")))]
    fn an_empty_system_string_is_dropped_as_python_does(
        #[case] system: serde_json::Value,
        #[case] expected: Option<serde_json::Value>,
    ) {
        let request: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "max_tokens": 16,
            "system": system,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let transformed = MINIMAX_MESSAGES_CONFIG
            .transform_anthropic_messages_request(request, &MessagesTransformContext::default())
            .unwrap();
        assert_eq!(
            serde_json::to_value(transformed)
                .unwrap()
                .get("system")
                .cloned(),
            expected
        );
    }
}
