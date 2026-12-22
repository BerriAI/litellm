//! DashScope's Anthropic-compatible Messages API: which base and key a call uses, on top of the
//! shared Anthropic request shaping.

use litellm_host::interceptors::RetriedRequest;
use litellm_http::request::without_headers;
use litellm_llms_types::{
    formats::messages::{MessagesOptionalParams, MessagesRequest},
    providers::anthropic::{BETA_HEADER, DEFAULT_HEADERS},
};
use litellm_python_compat::{truthy::first_truthy, urllib::urlsplit};
use litellm_router_types::LitellmParams;
use serde_json::Value;

use crate::{
    Error,
    anthropic::{
        common_utils::{
            ensure_api_route, has_anthropic_credential, strip_billing_metadata_from_system,
        },
        messages::{
            handler::shape_anthropic_messages_request,
            transformation::{
                ANTHROPIC_MESSAGES_CONFIG, replays_unsigned_thinking_at,
                retry_anthropic_messages_after_http_error, transform_messages_request,
            },
        },
    },
    base_llm::{
        auth::{Headers, ValidatedEnvironment},
        messages::{
            context::{MessagesShapeOptions, MessagesTransformContext},
            tools::ToolCustomField,
            transformation::{MessagesAuth, MessagesDialect, MessagesEndpoint, MessagesReply},
        },
    },
};

const API_KEY_ENV: &str = "DASHSCOPE_API_KEY";
const API_BASE_ENV: &str = "DASHSCOPE_API_BASE";
const MESSAGES_ROUTE: &str = "v1/messages";
const ANTHROPIC_PATH: &str = "/apps/anthropic";
const DEFAULT_BASE: &str = "https://dashscope.aliyuncs.com/apps/anthropic";

const DASHSCOPE_HOSTS: [&str; 3] = [
    "dashscope.aliyuncs.com",
    "dashscope-intl.aliyuncs.com",
    "dashscope-us.aliyuncs.com",
];
const WORKSPACE_HOST_SUFFIX: &str = ".maas.aliyuncs.com";
const EXCLUDED_WORKSPACE_PREFIXES: [&str; 2] = ["trial.", "token-plan."];

/// The paths a DashScope base may name one of its protocols by, each replaced by the Anthropic one.
const PROTOCOL_PATHS: [&str; 4] = [
    "/compatible-mode/v1",
    ANTHROPIC_PATH,
    "/api/v1",
    "/compatible-api/v1",
];

/// DashScope's Anthropic-compatible Messages API under `/apps/anthropic`. Python picks it only for
/// a base that names that path or a bare DashScope host, and the host settles that before the call.
pub struct DashScopeMessagesConfig;

pub const DASHSCOPE_MESSAGES_CONFIG: DashScopeMessagesConfig = DashScopeMessagesConfig;

impl MessagesEndpoint for DashScopeMessagesConfig {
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
        let base = dashscope_origin(&base)
            .map(|origin| format!("{origin}{ANTHROPIC_PATH}"))
            .unwrap_or(base);
        Ok(ensure_api_route(&base, MESSAGES_ROUTE))
    }

    fn checks_claude_signatures(
        &self,
        api_base: Option<&str>,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        !api_base.is_some_and(replays_unsigned_thinking_at)
    }
}

impl MessagesAuth for DashScopeMessagesConfig {
    fn secret_names(&self) -> &'static [&'static str] {
        &[API_KEY_ENV, API_BASE_ENV]
    }

    fn reads_module_api_key(&self) -> bool {
        true
    }

    fn skips_module_api_key(
        &self,
        _litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        env_lookup(API_KEY_ENV).is_some_and(|key| !self.is_unset_key(&key))
    }

    fn is_unset_key(&self, key: &str) -> bool {
        key.trim().is_empty()
    }

    /// Anthropic's own environment credentials are never read, so they never reach DashScope.
    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        model: &str,
        optional_params: &MessagesOptionalParams,
        litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let key = [api_key.map(str::to_owned), env_lookup(API_KEY_ENV)]
            .into_iter()
            .flatten()
            .map(|key| key.trim().to_owned())
            .find(|key| !key.is_empty());
        if key.is_none() && !has_anthropic_credential(&headers) {
            return Err(Error::Auth(litellm_auth::Error::MissingApiKey {
                provider: "DashScope",
                environment_variable: API_KEY_ENV,
            }));
        }
        ANTHROPIC_MESSAGES_CONFIG.validate_environment(
            headers,
            key.as_deref(),
            model,
            optional_params,
            litellm_params,
            &|_| None,
        )
    }
}

impl MessagesDialect for DashScopeMessagesConfig {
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

    /// Python filters `anthropic-beta` to the values its beta map lists for the provider, and it
    /// lists none for this one.
    fn request_headers(&self, headers: Headers, _request: &MessagesRequest) -> Headers {
        without_headers(headers, &[BETA_HEADER])
    }
}

impl MessagesReply for DashScopeMessagesConfig {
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

/// The scheme and host of a base on DashScope's own domains that names one of its protocols or no
/// path at all. Any other base is the caller's to spell out.
fn dashscope_origin(api_base: &str) -> Option<String> {
    let url = urlsplit(api_base);
    let scheme = url.scheme.to_ascii_lowercase();
    if !matches!(scheme.as_str(), "http" | "https")
        || !url.query.is_empty()
        || !url.fragment.is_empty()
        || !is_dashscope_host(url.netloc)
    {
        return None;
    }
    let path = url.path.trim_end_matches('/');
    let names_a_protocol = PROTOCOL_PATHS.iter().any(|protocol| {
        path.strip_prefix(protocol)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    });
    (path.is_empty() || names_a_protocol).then(|| format!("{scheme}://{}", url.netloc))
}

fn is_dashscope_host(netloc: &str) -> bool {
    let authority = netloc
        .rsplit_once('@')
        .map_or(netloc, |(_, authority)| authority);
    let host = authority
        .split_once(':')
        .map_or(authority, |(host, _)| host)
        .to_ascii_lowercase();
    DASHSCOPE_HOSTS.contains(&host.as_str())
        || (host.ends_with(WORKSPACE_HOST_SUFFIX)
            && !EXCLUDED_WORKSPACE_PREFIXES
                .iter()
                .any(|prefix| host.starts_with(prefix)))
}

#[cfg(test)]
mod tests {
    use litellm_auth::CredentialPlacement;
    use rstest::rstest;

    use super::*;
    use crate::base_llm::auth::AuthScheme;

    const MODEL: &str = "qwen-flash";

    #[rstest]
    #[case::default(
        None,
        None,
        "https://dashscope.aliyuncs.com/apps/anthropic/v1/messages"
    )]
    #[case::environment(
        None,
        Some("https://dashscope-intl.aliyuncs.com"),
        "https://dashscope-intl.aliyuncs.com/apps/anthropic/v1/messages"
    )]
    #[case::call_over_environment(
        Some("https://dashscope-us.aliyuncs.com/"),
        Some("https://dashscope-intl.aliyuncs.com"),
        "https://dashscope-us.aliyuncs.com/apps/anthropic/v1/messages"
    )]
    #[case::complete(
        Some("https://dashscope.aliyuncs.com/apps/anthropic/v1/messages"),
        None,
        "https://dashscope.aliyuncs.com/apps/anthropic/v1/messages"
    )]
    #[case::another_protocol(
        Some("https://dashscope.aliyuncs.com/compatible-mode/v1"),
        None,
        "https://dashscope.aliyuncs.com/apps/anthropic/v1/messages"
    )]
    #[case::workspace(
        Some("https://ws.cn-beijing.maas.aliyuncs.com"),
        None,
        "https://ws.cn-beijing.maas.aliyuncs.com/apps/anthropic/v1/messages"
    )]
    #[case::excluded_workspace(
        Some("https://trial.cn-beijing.maas.aliyuncs.com/apps/anthropic/x"),
        None,
        "https://trial.cn-beijing.maas.aliyuncs.com/apps/anthropic/x/v1/messages"
    )]
    #[case::unknown_path(
        Some("https://dashscope.aliyuncs.com/x/apps/anthropic"),
        None,
        "https://dashscope.aliyuncs.com/x/apps/anthropic/v1/messages"
    )]
    #[case::own_proxy(
        Some("https://proxy.test/apps/anthropic/"),
        None,
        "https://proxy.test/apps/anthropic/v1/messages"
    )]
    fn any_dashscope_base_reaches_its_messages_endpoint(
        #[case] api_base: Option<&str>,
        #[case] environment: Option<&str>,
        #[case] expected: &str,
    ) {
        let url = DASHSCOPE_MESSAGES_CONFIG.get_complete_url(
            api_base,
            MODEL,
            &LitellmParams::default(),
            false,
            &|name| {
                (name == API_BASE_ENV)
                    .then(|| environment.map(str::to_owned))
                    .flatten()
            },
        );
        assert_eq!(url.unwrap(), expected);
    }

    fn validated(
        api_key: Option<&str>,
        environment: &[(&str, &str)],
        headers: &[(&str, &str)],
    ) -> Result<ValidatedEnvironment, Error> {
        DASHSCOPE_MESSAGES_CONFIG.validate_environment(
            headers
                .iter()
                .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
                .collect(),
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
    }

    #[rstest]
    #[case::call(Some(" call "), &[(API_KEY_ENV, "secret")], "call")]
    #[case::blank_call(Some("  "), &[(API_KEY_ENV, " secret ")], "secret")]
    fn the_key_goes_out_trimmed_as_x_api_key(
        #[case] api_key: Option<&str>,
        #[case] environment: &[(&str, &str)],
        #[case] expected: &str,
    ) {
        let AuthScheme::Credential {
            placement: CredentialPlacement::Header("x-api-key"),
            secret,
        } = validated(api_key, environment, &[]).unwrap().auth
        else {
            panic!("the key goes in x-api-key");
        };
        assert_eq!(secret.expose(), expected);
    }

    #[rstest]
    #[case::authorization("Authorization")]
    #[case::x_api_key("X-Api-Key")]
    fn a_forwarded_credential_needs_no_key(#[case] name: &str) {
        let validated = validated(None, &[], &[(name, "caller")]).unwrap();
        assert!(matches!(validated.auth, AuthScheme::Forwarded));
    }

    #[rstest]
    #[case::nothing(&[])]
    #[case::anthropics_own_credentials(&[("ANTHROPIC_API_KEY", "a"), ("ANTHROPIC_AUTH_TOKEN", "b")])]
    fn a_call_without_a_dashscope_key_is_refused(#[case] environment: &[(&str, &str)]) {
        assert_eq!(
            validated(None, environment, &[]).unwrap_err(),
            Error::Auth(litellm_auth::Error::MissingApiKey {
                provider: "DashScope",
                environment_variable: API_KEY_ENV,
            })
        );
    }
}
