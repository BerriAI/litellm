//! OpenCode Go's Messages API: which base and key a call uses, on top of the shared Anthropic
//! request shaping.

use std::sync::LazyLock;

use fancy_regex::Regex;
use litellm_auth::CredentialPlacement;
use litellm_host::interceptors::RetriedRequest;
use litellm_http::request::without_headers;
use litellm_llms_types::{
    formats::messages::{MessagesOptionalParams, MessagesRequest},
    providers::anthropic::{BetaProvider, DEFAULT_HEADERS},
};
use litellm_python_compat::truthy::first_truthy;
use litellm_router_types::LitellmParams;
use litellm_secret_value::SecretValue;
use serde_json::Value;

use crate::{
    Error,
    anthropic::{
        common_utils::{ensure_api_route, strip_billing_metadata_from_system},
        messages::{
            handler::shape_anthropic_messages_request,
            transformation::{
                ANTHROPIC_MESSAGES_CONFIG, replays_unsigned_thinking_at,
                retry_anthropic_messages_after_http_error, transform_messages_request,
                update_headers_with_safeguards_beta,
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
};

const GO_API_KEY_ENV: &str = "OPENCODE_GO_API_KEY";
const API_KEY_ENV: &str = "OPENCODE_API_KEY";
const API_BASE_ENV: &str = "OPENCODE_GO_API_BASE";
const MESSAGES_ROUTE: &str = "v1/messages";
const DEFAULT_BASE: &str = "https://opencode.ai/inference/go";

/// A base on OpenCode's own host, with or without the protocol it serves there.
static SERVICE_BASE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\A(https://opencode\.ai/inference(?:/(?:go|us))?)(?:/(?:openai|anthropic|google))?(?:/v1|/v1beta)?/?\z")
        .expect("the pattern is valid")
});

/// OpenCode Go's Messages API. It serves only the models whose first cost map endpoint is
/// `/v1/messages`, which the host reads before the call.
pub struct OpenCodeGoMessagesConfig;

pub const OPENCODE_GO_MESSAGES_CONFIG: OpenCodeGoMessagesConfig = OpenCodeGoMessagesConfig;

impl MessagesEndpoint for OpenCodeGoMessagesConfig {
    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        _model: &str,
        _litellm_params: &LitellmParams,
        _stream: bool,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error> {
        let base = first_truthy([api_base.map(str::to_owned), env_lookup(API_BASE_ENV)])
            .filter(|base| !base.is_empty())
            .unwrap_or_else(|| DEFAULT_BASE.to_owned());
        let base = SERVICE_BASE.replace(&base, "${1}/anthropic");
        let base = base.trim_end_matches('/');
        Ok(ensure_api_route(
            base.strip_suffix("/v1").unwrap_or(base),
            MESSAGES_ROUTE,
        ))
    }

    fn checks_claude_signatures(
        &self,
        api_base: Option<&str>,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        !api_base.is_some_and(replays_unsigned_thinking_at)
    }
}

impl MessagesAuth for OpenCodeGoMessagesConfig {
    fn secret_names(&self) -> &'static [&'static str] {
        &[GO_API_KEY_ENV, API_KEY_ENV, API_BASE_ENV]
    }

    /// The OpenCode key always replaces a forwarded `authorization`.
    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        _model: &str,
        _optional_params: &MessagesOptionalParams,
        _litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let key = first_truthy([
            api_key.map(str::to_owned),
            env_lookup(GO_API_KEY_ENV),
            env_lookup(API_KEY_ENV),
        ])
        .filter(|key| !key.is_empty())
        .ok_or(Error::Auth(litellm_auth::Error::MissingApiKey {
            provider: "OpenCode Go",
            environment_variable: API_KEY_ENV,
        }))?;
        Ok(ValidatedEnvironment {
            headers: without_headers(headers, &["authorization"]),
            auth: AuthScheme::Credential {
                placement: CredentialPlacement::Bearer,
                secret: SecretValue::new(key),
            },
        })
    }
}

impl MessagesDialect for OpenCodeGoMessagesConfig {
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
        update_headers_with_safeguards_beta(headers, request, BetaProvider::Anthropic)
    }
}

impl MessagesReply for OpenCodeGoMessagesConfig {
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
    use crate::anthropic::common_utils::existing_betas;
    use litellm_llms_types::providers::anthropic::AnthropicBeta;

    const MODEL: &str = "minimax-m3";

    fn lookup<'a>(environment: &'a [(&str, &str)]) -> impl Fn(&str) -> Option<String> + 'a {
        |name| {
            environment
                .iter()
                .find(|(set, _)| *set == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    #[rstest]
    #[case::default(None, &[], "https://opencode.ai/inference/go/anthropic/v1/messages")]
    #[case::bare_service(Some("https://opencode.ai/inference/go"), &[], "https://opencode.ai/inference/go/anthropic/v1/messages")]
    #[case::another_protocol(Some("https://OpenCode.ai/inference/go/openai/v1/"), &[], "https://OpenCode.ai/inference/go/anthropic/v1/messages")]
    #[case::us_service(Some("https://opencode.ai/inference/us/google/v1beta"), &[], "https://opencode.ai/inference/us/anthropic/v1/messages")]
    #[case::service_from_environment(None, &[(API_BASE_ENV, "https://opencode.ai/inference")], "https://opencode.ai/inference/anthropic/v1/messages")]
    #[case::another_path(Some("https://opencode.ai/zen/go/v1"), &[], "https://opencode.ai/zen/go/v1/messages")]
    #[case::environment(None, &[(API_BASE_ENV, "https://env.test/")], "https://env.test/v1/messages")]
    #[case::call(Some("https://call.test/v1/"), &[(API_BASE_ENV, "https://env.test")], "https://call.test/v1/messages")]
    #[case::complete(Some("https://call.test/v1/messages/"), &[], "https://call.test/v1/messages")]
    fn the_messages_route_is_appended_once(
        #[case] api_base: Option<&str>,
        #[case] environment: &[(&str, &str)],
        #[case] expected: &str,
    ) {
        let url = OPENCODE_GO_MESSAGES_CONFIG.get_complete_url(
            api_base,
            MODEL,
            &LitellmParams::default(),
            false,
            &lookup(environment),
        );
        assert_eq!(url.unwrap(), expected);
    }

    #[rstest]
    fn safeguards_go_out_with_their_beta() {
        let request: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "safeguards": [{"type": "dangerous_tool_use"}]
        }))
        .unwrap();
        let headers = OPENCODE_GO_MESSAGES_CONFIG.request_headers(
            vec![("anthropic-beta".to_owned(), "other-2026-01-01".to_owned())],
            &request,
        );
        let betas = existing_betas(&headers);
        assert!(betas.contains(&AnthropicBeta::DangerousToolUse20260903));
        assert_eq!(betas.iter().count(), 2);
    }

    fn validated(
        api_key: Option<&str>,
        environment: &[(&str, &str)],
    ) -> Result<ValidatedEnvironment, Error> {
        OPENCODE_GO_MESSAGES_CONFIG.validate_environment(
            vec![
                ("authorization".to_owned(), "caller".to_owned()),
                ("x-kept".to_owned(), "kept".to_owned()),
            ],
            api_key,
            MODEL,
            &MessagesOptionalParams::default(),
            &LitellmParams::default(),
            &lookup(environment),
        )
    }

    #[rstest]
    #[case::call(Some("call"), &[(GO_API_KEY_ENV, "go")], "call")]
    #[case::go_key(None, &[(GO_API_KEY_ENV, "go"), (API_KEY_ENV, "shared")], "go")]
    #[case::shared_key(Some(""), &[(GO_API_KEY_ENV, ""), (API_KEY_ENV, "shared")], "shared")]
    fn the_key_replaces_the_callers_authorization(
        #[case] api_key: Option<&str>,
        #[case] environment: &[(&str, &str)],
        #[case] expected: &str,
    ) {
        let validated = validated(api_key, environment).unwrap();
        assert_eq!(
            validated.headers,
            vec![("x-kept".to_owned(), "kept".to_owned())]
        );
        let AuthScheme::Credential {
            placement: CredentialPlacement::Bearer,
            secret,
        } = validated.auth
        else {
            panic!("the key goes out as a bearer token");
        };
        assert_eq!(secret.expose(), expected);
    }

    #[rstest]
    fn a_forwarded_credential_does_not_stand_in_for_the_key() {
        assert_eq!(
            validated(None, &[]).unwrap_err(),
            Error::Auth(litellm_auth::Error::MissingApiKey {
                provider: "OpenCode Go",
                environment_variable: API_KEY_ENV,
            })
        );
    }
}
