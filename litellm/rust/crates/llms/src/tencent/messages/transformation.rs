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
        common_utils::{keyed_environment, strip_billing_metadata_from_system},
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

const API_KEY_ENV: &str = "TENCENT_API_KEY";
const API_BASE_ENV: &str = "TENCENT_API_BASE";
const ANTHROPIC_API_BASE_ENV: &str = "TENCENT_ANTHROPIC_API_BASE";
const DEFAULT_BASE: &str = "https://tokenhub-intl.tencentcloudmaas.com";

pub struct TencentMessagesConfig;
pub const TENCENT_MESSAGES_CONFIG: TencentMessagesConfig = TencentMessagesConfig;

impl MessagesEndpoint for TencentMessagesConfig {
    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        _model: &str,
        _params: &LitellmParams,
        _stream: bool,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error> {
        let base = resolve_non_empty(api_base, env, &[ANTHROPIC_API_BASE_ENV, API_BASE_ENV])
            .unwrap_or_else(|| DEFAULT_BASE.into());
        let base = base.trim_end_matches('/');
        if base.ends_with(MESSAGES_PATH) {
            return Ok(base.into());
        }
        let base = base
            .strip_suffix("/v1/chat/completions")
            .or_else(|| base.strip_suffix("/v1"))
            .unwrap_or(base);
        Ok(format!("{base}{MESSAGES_PATH}"))
    }
    fn checks_claude_signatures(
        &self,
        _api_base: Option<&str>,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        false
    }
}

impl MessagesAuth for TencentMessagesConfig {
    fn reads_module_api_key(&self) -> bool {
        true
    }

    fn secret_names(&self) -> &'static [&'static str] {
        &[API_KEY_ENV, ANTHROPIC_API_BASE_ENV, API_BASE_ENV]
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
                provider: "Tencent",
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

impl MessagesDialect for TencentMessagesConfig {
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

    /// Python filters every beta out, since its beta config lists none for Tencent.
    fn request_headers(&self, headers: Headers, _request: &MessagesRequest) -> Headers {
        BetaPolicy::Drop.apply(headers)
    }
}

impl MessagesReply for TencentMessagesConfig {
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
    #[case::versioned("https://proxy.test/v1", "https://proxy.test/v1/messages")]
    #[case::chat_endpoint(
        "https://proxy.test/v1/chat/completions/",
        "https://proxy.test/v1/messages"
    )]
    fn endpoint_is_appended_once(#[case] base: &str, #[case] expected: &str) {
        assert_eq!(
            TENCENT_MESSAGES_CONFIG.get_complete_url(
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
    #[case::default(None, None, None, &format!("{DEFAULT_BASE}{MESSAGES_PATH}"))]
    #[case::explicit(
        Some("https://explicit.test"),
        Some("https://anthropic.test"),
        Some("https://env.test"),
        "https://explicit.test/v1/messages"
    )]
    #[case::anthropic_base(
        None,
        Some("https://anthropic.test"),
        Some("https://env.test"),
        "https://anthropic.test/v1/messages"
    )]
    #[case::generic_base(
        None,
        None,
        Some("https://env.test/v1"),
        "https://env.test/v1/messages"
    )]
    #[case::blank_anthropic_base(
        None,
        Some(" "),
        Some("https://env.test"),
        "https://env.test/v1/messages"
    )]
    #[case::blank_explicit(
        Some(" "),
        Some("https://anthropic.test/v1/messages/"),
        None,
        "https://anthropic.test/v1/messages"
    )]
    fn base_precedence(
        #[case] base: Option<&str>,
        #[case] anthropic_base: Option<&str>,
        #[case] generic_base: Option<&str>,
        #[case] expected: &str,
    ) {
        let env = |name: &str| match name {
            ANTHROPIC_API_BASE_ENV => anthropic_base.map(str::to_owned),
            API_BASE_ENV => generic_base.map(str::to_owned),
            _ => None,
        };
        assert_eq!(
            TENCENT_MESSAGES_CONFIG.get_complete_url(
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
        let environment = TENCENT_MESSAGES_CONFIG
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
            TENCENT_MESSAGES_CONFIG.skips_module_api_key(&LitellmParams::default(), &env),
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
        let transformed = TENCENT_MESSAGES_CONFIG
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
