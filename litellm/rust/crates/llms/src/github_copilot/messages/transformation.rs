//! Claude on GitHub Copilot's own Messages route, with the login the host holds.

use litellm_host::interceptors::RetriedRequest;
use litellm_http::request::{with_default_headers, with_header, without_headers};
use litellm_llms_types::{
    formats::messages::{MessagesOptionalParams, MessagesRequest, MessagesResponse},
    providers::anthropic::DEFAULT_HEADERS,
};
use litellm_router_types::LitellmParams;
use serde_json::Value;

use super::{documents::text_documents_as_text, usage::with_cache_counts};
use crate::{
    Error,
    anthropic::{
        common_utils::ensure_api_route,
        messages::{
            handler::shape_anthropic_messages_request,
            transformation::{
                ANTHROPIC_MESSAGES_CONFIG, retry_anthropic_messages_after_http_error,
                transform_messages_request, update_headers_without_compaction_beta,
            },
        },
    },
    base_llm::{
        auth::{AuthScheme, Headers, HostLogin, LoggedIn, ValidatedEnvironment},
        messages::{
            context::{MessagesShapeOptions, MessagesTransformContext},
            tools::ToolCustomField,
            transformation::{MessagesAuth, MessagesDialect, MessagesEndpoint, MessagesReply},
        },
    },
};

const HOST_LOGIN_PROVIDER: &str = "github_copilot";
const DEFAULT_API_BASE: &str = "https://api.githubcopilot.com";
const MESSAGES_ROUTE: &str = "v1/messages";
const COPILOT_USAGE: &str = "copilot_usage";
const MESSAGES_PROXY_HEADERS: [(&str, &str); 3] = [
    ("openai-intent", "messages-proxy"),
    ("x-interaction-type", "messages-proxy"),
    ("x-github-api-version", "2026-06-01"),
];

pub struct GithubCopilotMessagesConfig;

pub const GITHUB_COPILOT_MESSAGES_CONFIG: GithubCopilotMessagesConfig = GithubCopilotMessagesConfig;

impl MessagesEndpoint for GithubCopilotMessagesConfig {
    /// The login's base replaces the call's, which would otherwise receive the Copilot token.
    fn select_endpoint(
        &self,
        params: LitellmParams,
        _model: &str,
        logged_in: LoggedIn,
        _supported_regions: &[String],
        _env: &dyn Fn(&str) -> Option<String>,
    ) -> LitellmParams {
        LitellmParams {
            api_base: Some(
                logged_in
                    .api_base
                    .unwrap_or_else(|| DEFAULT_API_BASE.to_owned()),
            ),
            ..params
        }
    }

    fn get_complete_url(
        &self,
        _api_base: Option<&str>,
        _model: &str,
        params: &LitellmParams,
        _stream: bool,
        _env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error> {
        Ok(ensure_api_route(
            params.api_base.as_deref().unwrap_or(DEFAULT_API_BASE),
            MESSAGES_ROUTE,
        ))
    }
}

impl MessagesAuth for GithubCopilotMessagesConfig {
    fn secret_names(&self) -> &'static [&'static str] {
        &[]
    }

    fn validate_environment(
        &self,
        headers: Headers,
        _api_key: Option<&str>,
        model: &str,
        _optional_params: &MessagesOptionalParams,
        _params: &LitellmParams,
        _env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        Ok(ValidatedEnvironment {
            headers,
            auth: AuthScheme::HostLogin(Box::new(HostLogin {
                provider: HOST_LOGIN_PROVIDER,
                model: model.to_owned(),
                key: None,
                api_base: None,
                unhosted: litellm_auth::Error::CredentialAcquisition(
                    litellm_auth::ErrorDetail::Unresolved {
                        subject: "GitHub Copilot login without a Python host",
                    },
                ),
            })),
        })
    }

    fn skips_module_api_key(
        &self,
        _params: &LitellmParams,
        _env: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        true
    }
}

impl MessagesDialect for GithubCopilotMessagesConfig {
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
        let request = text_documents_as_text(request, context.drops_unsupported_params)?;
        transform_messages_request(request, context)
    }

    fn default_headers(&self) -> &'static [(&'static str, &'static str)] {
        &[]
    }

    fn request_headers(&self, headers: Headers, request: &MessagesRequest) -> Headers {
        update_headers_without_compaction_beta(
            with_default_headers(messages_proxy_headers(headers), DEFAULT_HEADERS),
            request,
        )
    }
}

impl MessagesReply for GithubCopilotMessagesConfig {
    fn transform_anthropic_messages_response(
        &self,
        _model: &str,
        response: MessagesResponse,
    ) -> Result<MessagesResponse, Error> {
        let usage = response
            .usage
            .map(|usage| with_cache_counts(usage, response.extra.get(COPILOT_USAGE)));
        Ok(MessagesResponse { usage, ..response })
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

fn messages_proxy_headers(headers: Headers) -> Headers {
    MESSAGES_PROXY_HEADERS
        .into_iter()
        .fold(headers, |headers, (name, value)| {
            with_header(without_headers(headers, &[name]), name, value.to_owned())
        })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn params(api_base: Option<&str>) -> LitellmParams {
        serde_json::from_value(json!({"model": "claude-opus-5.5", "api_base": api_base})).unwrap()
    }

    #[rstest]
    #[case::advertised(
        Some("https://api.enterprise.test/"),
        "https://api.enterprise.test/v1/messages"
    )]
    #[case::default(None, "https://api.githubcopilot.com/v1/messages")]
    fn only_the_logins_base_is_called(#[case] logged_in: Option<&str>, #[case] expected: &str) {
        let selected = GITHUB_COPILOT_MESSAGES_CONFIG.select_endpoint(
            params(Some("https://caller.test")),
            "claude-opus-5.5",
            LoggedIn {
                api_base: logged_in.map(str::to_owned),
                ..LoggedIn::default()
            },
            &[],
            &|_| None,
        );
        let url = GITHUB_COPILOT_MESSAGES_CONFIG
            .get_complete_url(
                Some("https://caller.test"),
                "claude-opus-5.5",
                &selected,
                false,
                &|_| None,
            )
            .unwrap();
        assert_eq!(url, expected);
    }

    #[rstest]
    fn a_call_logs_in_through_its_host_whatever_key_it_names() {
        let validated = GITHUB_COPILOT_MESSAGES_CONFIG
            .validate_environment(
                Vec::new(),
                Some("caller"),
                "claude-opus-5.5",
                &MessagesOptionalParams::default(),
                &params(None),
                &|_| None,
            )
            .unwrap();
        let AuthScheme::HostLogin(login) = validated.auth else {
            panic!("the host logs in")
        };
        assert_eq!(login.provider, HOST_LOGIN_PROVIDER);
        assert!(login.key.is_none());
    }

    #[rstest]
    fn the_messages_proxy_headers_replace_the_callers() {
        let sent = messages_proxy_headers(vec![
            ("OpenAI-Intent".into(), "conversation-panel".into()),
            ("x-trace".into(), "1".into()),
        ]);
        assert_eq!(
            sent,
            [("x-trace", "1")]
                .into_iter()
                .chain(MESSAGES_PROXY_HEADERS)
                .map(|(name, value)| (name.to_owned(), value.to_owned()))
                .collect::<Vec<_>>()
        );
    }

    #[rstest]
    #[case::defaults(
        &[],
        json!({}),
        &[("anthropic-version", "2023-06-01"), ("content-type", "application/json")]
    )]
    #[case::callers_in_any_case(
        &[("Anthropic-Version", "2024-01-01"), ("Content-Type", "text/plain")],
        json!({}),
        &[("Anthropic-Version", "2024-01-01"), ("Content-Type", "text/plain")]
    )]
    #[case::no_compaction_beta(
        &[],
        json!({"compaction": {"type": "auto"}, "speed": "fast"}),
        &[
            ("anthropic-version", "2023-06-01"),
            ("content-type", "application/json"),
            ("anthropic-beta", "fast-mode-2026-02-01"),
        ]
    )]
    fn a_call_sends_what_the_caller_left_out(
        #[case] headers: &[(&str, &str)],
        #[case] fields: Value,
        #[case] expected: &[(&str, &str)],
    ) {
        let Value::Object(fields) = fields else {
            panic!("fields are an object")
        };
        let request: MessagesRequest = serde_json::from_value(Value::Object(
            [
                ("model".to_owned(), json!("claude-opus-5.5")),
                ("messages".to_owned(), json!([])),
            ]
            .into_iter()
            .chain(fields)
            .collect(),
        ))
        .unwrap();
        let owned = |pairs: &[(&str, &str)]| -> Headers {
            pairs
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect()
        };
        let mut sent = GITHUB_COPILOT_MESSAGES_CONFIG.request_headers(owned(headers), &request);
        let mut expected = [owned(expected), owned(&MESSAGES_PROXY_HEADERS)].concat();
        sent.sort();
        expected.sort();
        assert_eq!(sent, expected);
    }

    #[rstest]
    fn a_reply_counts_the_cache_copilot_reports() {
        let response: MessagesResponse = serde_json::from_value(json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
            "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": 1},
            "copilot_usage": {"token_details": [{"token_type": "cache_read", "token_count": 4}]},
        }))
        .unwrap();
        let transformed = GITHUB_COPILOT_MESSAGES_CONFIG
            .transform_anthropic_messages_response("m", response)
            .unwrap();
        assert_eq!(
            transformed.usage,
            Some(json!({"input_tokens": 1, "cache_read_input_tokens": 4}))
        );
    }
}
