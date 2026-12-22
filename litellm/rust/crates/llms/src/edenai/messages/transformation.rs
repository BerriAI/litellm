use crate::anthropic::messages::transformation::{
    ANTHROPIC_MESSAGES_CONFIG, retry_anthropic_messages_after_http_error,
};
use litellm_auth::CredentialPlacement;
use litellm_host::interceptors::RetriedRequest;
use litellm_secret_value::SecretValue;

use litellm_env::resolve_non_empty;
use litellm_llms_types::formats::messages::{
    MessagesOptionalParams, MessagesRequest, MessagesResponse,
};
use litellm_llms_types::providers::anthropic::DEFAULT_HEADERS;
use litellm_python_compat::number::float_of;
use litellm_router_types::LitellmParams;
use serde_json::Value;

use crate::{
    Error,
    anthropic::{
        common_utils::{
            has_anthropic_credential, merge_beta_headers, strip_billing_metadata_from_system,
        },
        messages::{
            handler::shape_anthropic_messages_request,
            transformation::{
                reshaped_param_betas, transform_messages_request,
                update_headers_with_anthropic_beta,
            },
        },
    },
    base_llm::{
        auth::AuthScheme,
        messages::{
            context::{MessagesShapeOptions, MessagesTransformContext},
            transformation::{
                Headers, MessagesAuth, MessagesDialect, MessagesEndpoint, MessagesReply,
                ValidatedEnvironment,
            },
        },
    },
    openai_like::messages::transformation::{
        complete_messages_url, portable_cache_control, with_lowercase_default_names,
        without_unserved_safeguards,
    },
};

const API_KEY_ENV: &str = "EDENAI_API_KEY";
const API_BASE_ENV: &str = "EDENAI_API_BASE";
const DEFAULT_BASE: &str = "https://api.edenai.run/v3";

pub struct EdenAiMessagesConfig;
pub const EDENAI_MESSAGES_CONFIG: EdenAiMessagesConfig = EdenAiMessagesConfig;

impl MessagesEndpoint for EdenAiMessagesConfig {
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
        Ok(complete_messages_url(&base))
    }
}

impl MessagesAuth for EdenAiMessagesConfig {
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
        optional_params: &MessagesOptionalParams,
        _params: &LitellmParams,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error> {
        let key = resolve_non_empty(api_key, env, &[API_KEY_ENV]).ok_or(Error::Auth(
            litellm_auth::Error::MissingApiKey {
                provider: "Eden AI",
                environment_variable: API_KEY_ENV,
            },
        ))?;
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
        Ok(ValidatedEnvironment {
            headers,
            auth: AuthScheme::Credential {
                placement: CredentialPlacement::Bearer,
                secret: SecretValue::new(key),
            },
        })
    }
}

impl MessagesDialect for EdenAiMessagesConfig {
    fn filters_beta_headers(&self) -> bool {
        false
    }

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
        portable_cache_control(body)
    }
}

impl MessagesReply for EdenAiMessagesConfig {
    fn reported_cost(&self, response: &MessagesResponse) -> Option<serde_json::Number> {
        let cost = match response.extra.get("cost")? {
            Value::Number(cost) => cost.as_f64()?,
            cost @ Value::String(_) => float_of(cost).ok()?,
            _ => return None,
        };
        if cost < 0.0 {
            return None;
        }
        serde_json::Number::from_f64(cost)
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

#[cfg(test)]
mod tests {
    use litellm_llms_types::providers::anthropic::AnthropicBeta;
    use rstest::rstest;

    use super::*;
    use crate::anthropic::common_utils::existing_betas;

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
        let transformed = EDENAI_MESSAGES_CONFIG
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

    fn headers(pairs: &[(&str, &str)]) -> Headers {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn params(fields: Value) -> MessagesOptionalParams {
        serde_json::from_value(fields).unwrap()
    }

    fn validated(sent: Headers, optional_params: &MessagesOptionalParams) -> Headers {
        EDENAI_MESSAGES_CONFIG
            .validate_environment(
                sent,
                Some("key"),
                "test-model",
                optional_params,
                &LitellmParams::default(),
                &|_| None,
            )
            .unwrap()
            .headers
    }

    #[rstest]
    #[case::clear_thinking(serde_json::json!({"context_management": {"edits": [{"type": "clear_thinking_20251015"}]}}), AnthropicBeta::ContextManagement20250627)]
    #[case::display_updates(serde_json::json!({"thinking": {"type": "adaptive", "display": "updates"}}), AnthropicBeta::ThinkingDisplayUpdates20260818)]
    #[case::block_binding(serde_json::json!({"thinking": {"type": "adaptive", "block_binding": "none"}}), AnthropicBeta::ThinkingBindingControls20260801)]
    fn betas_name_the_params_the_caller_sent_even_when_the_transform_drops_them(
        #[case] fields: Value,
        #[case] beta: AnthropicBeta,
    ) {
        let sent = validated(
            headers(&[("anthropic-beta", "other-2026-01-01")]),
            &params(fields),
        );
        let betas = existing_betas(&sent);
        assert!(betas.contains(&beta));
        assert_eq!(betas.iter().count(), 2);
    }

    #[test]
    fn a_callers_version_replaces_the_default_whatever_its_case() {
        assert_eq!(
            validated(
                headers(&[("Anthropic-Version", "2024-01-01")]),
                &MessagesOptionalParams::default(),
            ),
            headers(&[("anthropic-version", "2024-01-01")])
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
        let request: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "safeguards": [{"type": "dangerous_tool_use"}]
        }))
        .unwrap();
        let (sent, headers) = EDENAI_MESSAGES_CONFIG
            .finalize_request(
                request,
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
}
