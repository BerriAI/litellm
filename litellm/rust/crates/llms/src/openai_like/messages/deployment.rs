use litellm_auth::CredentialPlacement;
use litellm_host::interceptors::RetriedRequest;
use litellm_llms_types::{
    formats::messages::{MessagesOptionalParams, MessagesRequest},
    providers::anthropic::{BetaProvider, DEFAULT_HEADERS},
};
use litellm_router_types::LitellmParams;
use litellm_secret_value::SecretValue;
use serde_json::Value;

use super::transformation::{
    complete_messages_url, portable_cache_control, with_lowercase_default_names,
};
use crate::{
    Error, ErrorDetail,
    anthropic::{
        beta_gated_fields::strip_beta_gated_request,
        common_utils::{existing_betas, has_anthropic_credential, merge_beta_headers},
        messages::{
            handler::{
                shape_anthropic_messages_request,
                shape_anthropic_messages_request_keeping_tool_use_ids,
            },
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
};

/// A deployment's own `/v1/messages`, opted into with `model_info.supported_endpoints`. The
/// Anthropic payload goes out untranslated to the deployment's base with the deployment's key.
#[derive(Debug, PartialEq, Eq)]
pub struct DeploymentMessagesConfig {
    cache_control_ttl: bool,
    renames_tool_use_ids: bool,
}

static CONFIGS: [DeploymentMessagesConfig; 4] = [
    DeploymentMessagesConfig {
        cache_control_ttl: false,
        renames_tool_use_ids: false,
    },
    DeploymentMessagesConfig {
        cache_control_ttl: false,
        renames_tool_use_ids: true,
    },
    DeploymentMessagesConfig {
        cache_control_ttl: true,
        renames_tool_use_ids: false,
    },
    DeploymentMessagesConfig {
        cache_control_ttl: true,
        renames_tool_use_ids: true,
    },
];

/// The config of a deployment that takes cache ttls or not, on a provider whose tool use ids are
/// renamed before the first send or only once the endpoint refuses them.
pub fn deployment_messages_config(
    cache_control_ttl: bool,
    renames_tool_use_ids: bool,
) -> &'static DeploymentMessagesConfig {
    &CONFIGS[usize::from(cache_control_ttl) * 2 + usize::from(renames_tool_use_ids)]
}

impl MessagesEndpoint for DeploymentMessagesConfig {
    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        _model: &str,
        _litellm_params: &LitellmParams,
        _stream: bool,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error> {
        api_base
            .filter(|base| !base.is_empty())
            .map(complete_messages_url)
            .ok_or(Error::InvalidRequest(ErrorDetail::MissingApiBase))
    }

    fn checks_claude_signatures(
        &self,
        api_base: Option<&str>,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        !api_base.is_some_and(replays_unsigned_thinking_at)
    }
}

impl MessagesAuth for DeploymentMessagesConfig {
    fn secret_names(&self) -> &'static [&'static str] {
        &[]
    }

    /// Azure AI's host hands its module key to every call, and Python's passthrough never reads one.
    fn skips_module_api_key(
        &self,
        _litellm_params: &LitellmParams,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        true
    }

    /// Only the deployment's own key is sent, and a deployment without one is called without
    /// authentication.
    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        _model: &str,
        optional_params: &MessagesOptionalParams,
        _litellm_params: &LitellmParams,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let headers = merge_beta_headers(
            with_lowercase_default_names(headers),
            reshaped_param_betas(optional_params),
        );
        let auth = match api_key.filter(|key| !key.is_empty()) {
            Some(key) if !has_anthropic_credential(&headers) => AuthScheme::Credential {
                placement: CredentialPlacement::Bearer,
                secret: SecretValue::new(key.to_owned()),
            },
            _ => AuthScheme::Forwarded,
        };
        Ok(ValidatedEnvironment { headers, auth })
    }
}

impl MessagesDialect for DeploymentMessagesConfig {
    fn filters_beta_headers(&self) -> bool {
        false
    }

    fn shape_request(
        &self,
        request: MessagesRequest,
        options: MessagesShapeOptions,
    ) -> Result<MessagesRequest, Error> {
        if self.renames_tool_use_ids {
            shape_anthropic_messages_request(request, options)
        } else {
            shape_anthropic_messages_request_keeping_tool_use_ids(request, options)
        }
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
        transform_messages_request(request, &context.keeping_display_updates())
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
        let stripped = strip_beta_gated_request(
            request,
            &existing_betas(&headers),
            context.drops_unsupported_params,
            context.thinking.capabilities.supports_per_turn_effort,
            BetaProvider::Anthropic,
        );
        Ok((stripped, headers))
    }

    fn wire_body(&self, body: Value) -> Value {
        if self.cache_control_ttl {
            return body;
        }
        portable_cache_control(body)
    }
}

impl MessagesReply for DeploymentMessagesConfig {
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
    use super::*;
    use rstest::rstest;
    use serde_json::json;

    fn headers(pairs: &[(&str, &str)]) -> Headers {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn sent_key(headers: Headers, api_key: Option<&str>) -> Option<String> {
        let validated = deployment_messages_config(false, false)
            .validate_environment(
                headers,
                api_key,
                "some-model",
                &MessagesOptionalParams::default(),
                &LitellmParams::default(),
                &|name| Some(format!("{name}-value")),
            )
            .unwrap();
        match validated.auth {
            AuthScheme::Credential {
                placement: CredentialPlacement::Bearer,
                secret,
            } => Some(secret.expose().to_owned()),
            AuthScheme::Forwarded => None,
            other => panic!("unexpected {other:?}"),
        }
    }

    #[rstest]
    #[case::ttl_and_renaming(true, true)]
    #[case::ttl(true, false)]
    #[case::renaming(false, true)]
    #[case::neither(false, false)]
    fn each_deployment_gets_the_config_it_asked_for(#[case] ttl: bool, #[case] renames: bool) {
        assert_eq!(
            deployment_messages_config(ttl, renames),
            &DeploymentMessagesConfig {
                cache_control_ttl: ttl,
                renames_tool_use_ids: renames,
            }
        );
    }

    #[rstest]
    #[case::root("https://host.test", Some("https://host.test/v1/messages"))]
    #[case::version("https://host.test/v1/", Some("https://host.test/v1/messages"))]
    #[case::complete(
        "https://host.test/v1/messages/",
        Some("https://host.test/v1/messages")
    )]
    #[case::unset("", None)]
    fn the_base_is_the_deployments_or_the_call_is_refused(
        #[case] api_base: &str,
        #[case] expected: Option<&str>,
    ) {
        let url = deployment_messages_config(false, false).get_complete_url(
            Some(api_base),
            "some-model",
            &LitellmParams::default(),
            false,
            &|_| Some("https://env.test".into()),
        );
        assert_eq!(url.ok().as_deref(), expected);
    }

    #[rstest]
    #[case::deployment_key(&[], Some("key"), Some("key"))]
    #[case::no_key_reads_no_secret(&[], None, None)]
    #[case::blank_key(&[], Some(""), None)]
    #[case::forwarded_authorization(&[("Authorization", "caller")], Some("key"), None)]
    #[case::forwarded_x_api_key(&[("x-api-key", "caller")], Some("key"), None)]
    fn only_the_deployments_own_key_is_sent(
        #[case] forwarded: &[(&str, &str)],
        #[case] api_key: Option<&str>,
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(sent_key(headers(forwarded), api_key).as_deref(), expected);
    }

    #[rstest]
    #[case::opted_in(true, json!({"type": "ephemeral", "ttl": "1h"}))]
    #[case::reduced(false, json!({"type": "ephemeral"}))]
    fn cache_ttls_reach_only_a_deployment_that_takes_them(#[case] ttl: bool, #[case] sent: Value) {
        let body = json!({"system": [{"type": "text", "text": "s", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]});
        assert_eq!(
            deployment_messages_config(ttl, false).wire_body(body)["system"][0]["cache_control"],
            sent
        );
    }
}
