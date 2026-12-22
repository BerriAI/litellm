use litellm_host::interceptors::RetriedRequest;
use litellm_llms_types::formats::messages::{
    MessagesOptionalParams, MessagesRequest, MessagesResponse,
};
use litellm_router_types::LitellmParams;
use litellm_secret_value::SecretValue;
use serde_json::{Map, Value};

use super::{
    context::{MessagesModelCapabilities, MessagesShapeOptions, MessagesTransformContext},
    tools::ToolCustomField,
};

pub use crate::base_llm::auth::{Headers, LoggedIn, ValidatedEnvironment};
use crate::{Error, base_llm::messages::streaming::StreamDecoder};

pub enum FederatedEnvironment {
    Validated(ValidatedEnvironment),
    Unauthenticated {
        headers: Headers,
        missing: Error,
        federate: fn(Headers, SecretValue) -> ValidatedEnvironment,
    },
}

/// Where a Messages provider is addressed: the endpoint a call selects, the URL it goes to and
/// the header edits that URL needs.
pub trait MessagesEndpoint {
    /// The connection params with the endpoint chosen from what is known only once the call is
    /// authenticated: the login's identity and the model map's `supported_regions`. Most
    /// providers resolve their endpoint from params and env inside `get_complete_url` instead.
    fn select_endpoint(
        &self,
        litellm_params: LitellmParams,
        _model: &str,
        _logged_in: LoggedIn,
        _supported_regions: &[String],
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> LitellmParams {
        litellm_params
    }
    fn get_complete_url(
        &self,
        api_base: Option<&str>,
        model: &str,
        litellm_params: &LitellmParams,
        stream: bool,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<String, Error>;
    fn headers_for_url(&self, headers: Headers, _url: &str) -> Headers {
        headers
    }
    fn checks_claude_signatures(
        &self,
        _api_base: Option<&str>,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        true
    }
}

/// How a Messages provider authenticates: the secrets it reads and the credential it validates
/// and names for the call.
pub trait MessagesAuth {
    fn secret_names(&self) -> &'static [&'static str];
    /// Secrets read only on some paths, as Python's lazy `get_secret_str` calls are: resolved
    /// just before `validate_environment`, and only when this call names them. `python_host` is
    /// whether the route has a Python host for flows only Python runs.
    fn deferred_secret_names(
        &self,
        _python_host: bool,
        _headers: &Headers,
        _api_key: Option<&str>,
        _api_base: Option<&str>,
        _litellm_params: &LitellmParams,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> &'static [&'static str] {
        &[]
    }
    /// Shapes the forwarded headers and names the credential, the way Python's
    /// `validate_environment` does, without applying it: `resolve_auth` does that once
    /// for every config.
    fn validate_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        model: &str,
        optional_params: &MessagesOptionalParams,
        litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<ValidatedEnvironment, Error>;
    fn validate_federated_environment(
        &self,
        headers: Headers,
        api_key: Option<&str>,
        model: &str,
        optional_params: &MessagesOptionalParams,
        litellm_params: &LitellmParams,
        env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<FederatedEnvironment, Error> {
        self.validate_environment(
            headers,
            api_key,
            model,
            optional_params,
            litellm_params,
            env_lookup,
        )
        .map(FederatedEnvironment::Validated)
    }

    /// Whether the provider's config falls back to `litellm.api_key`.
    fn reads_module_api_key(&self) -> bool {
        false
    }

    /// Whether Python's config passes over a key of this value for the next one it reads.
    fn is_unset_key(&self, key: &str) -> bool {
        key.is_empty()
    }

    /// Whether `litellm.api_key` is left out of this call because a credential the provider reads
    /// before it is there.
    fn skips_module_api_key(
        &self,
        _litellm_params: &LitellmParams,
        _env_lookup: &dyn Fn(&str) -> Option<String>,
    ) -> bool {
        false
    }
}

/// How a Messages provider's body and headers differ from the request the caller sent: every edit
/// from shaping to the JSON on the wire, and what the call logs.
pub trait MessagesDialect {
    /// Whether the provider takes only the `anthropic-beta` values its beta map row lists, so the
    /// caller's are filtered before they are sent.
    fn filters_beta_headers(&self) -> bool {
        true
    }
    /// Whether the provider keeps a message `thread` on its side.
    fn supports_message_threads(&self) -> bool {
        false
    }
    /// Whether the provider takes `resumption` and `server_timeout_minutes`. Both need the resumption
    /// beta, so a provider that is not sent the beta rejects them as extra inputs.
    fn supports_resumption(&self) -> bool {
        false
    }
    /// Whether the provider takes the `diagnostics` field.
    fn supports_diagnostics(&self) -> bool {
        true
    }
    fn shape_request(
        &self,
        request: MessagesRequest,
        _options: MessagesShapeOptions,
    ) -> Result<MessagesRequest, Error> {
        Ok(request)
    }
    fn clamp_requested_effort(
        &self,
        request: MessagesRequest,
        _capabilities: &MessagesModelCapabilities,
    ) -> Result<MessagesRequest, Error> {
        Ok(request)
    }
    fn without_dropped_thinking(
        &self,
        request: MessagesRequest,
        _context: &MessagesTransformContext,
    ) -> MessagesRequest {
        request
    }
    /// The requested params the call logs as its model parameters.
    fn logged_params(
        &self,
        params: MessagesOptionalParams,
        _context: &MessagesTransformContext,
    ) -> Result<MessagesOptionalParams, Error> {
        Ok(params)
    }
    fn tool_custom_field(&self, _model: &str) -> ToolCustomField {
        ToolCustomField::Keep
    }
    fn native_output_fallback(
        &self,
        _request: &MessagesRequest,
        _context: &MessagesTransformContext,
    ) -> Option<MessagesTransformContext> {
        None
    }
    /// The request without the params the deployment says its endpoint rejects, dropped before
    /// the transform so no beta is chosen for them.
    fn without_rejected_params(
        &self,
        request: MessagesRequest,
        _params: &LitellmParams,
    ) -> Result<MessagesRequest, Error> {
        Ok(request)
    }
    fn transform_anthropic_messages_request(
        &self,
        request: MessagesRequest,
        _context: &MessagesTransformContext,
    ) -> Result<MessagesRequest, Error> {
        Ok(request)
    }
    fn request_body(
        &self,
        request: MessagesRequest,
        _headers: &Headers,
        _url: &str,
        _drop_params: bool,
    ) -> Result<MessagesRequest, Error> {
        Ok(request)
    }
    fn default_headers(&self) -> &'static [(&'static str, &'static str)] {
        &[("content-type", "application/json")]
    }
    fn request_headers(&self, headers: Headers, _request: &MessagesRequest) -> Headers {
        headers
    }
    /// The request steps Python runs once the final `anthropic-beta` header is known, which
    /// read that header, must not change which betas the request asks for, or rewrite the
    /// headers that go out with the body.
    fn finalize_request(
        &self,
        request: MessagesRequest,
        headers: Headers,
        _context: &MessagesTransformContext,
    ) -> Result<(MessagesRequest, Headers), Error> {
        Ok((request, headers))
    }
    /// The JSON that goes on the wire, for a host whose body differs from the typed request:
    /// Python's configs `pop("model")` when the model is addressed by the URL.
    fn wire_body(&self, body: Value) -> Value {
        body
    }
    /// The model Python's handler logs the call under, once `get_llm_provider` has resolved it.
    fn logged_model(&self, model: &str) -> String {
        model.to_string()
    }
}

/// How a Messages provider's reply is read: the response transform, the stream decoder, the cost it
/// reports and which failures retry.
pub trait MessagesReply {
    fn transform_anthropic_messages_response(
        &self,
        _model: &str,
        response: MessagesResponse,
    ) -> Result<MessagesResponse, Error> {
        Ok(response)
    }
    /// A reply body that did not parse as a message, such as a 200 error envelope, as the caller gets it.
    fn transform_unchecked_response(
        &self,
        body: Map<String, Value>,
    ) -> Result<Map<String, Value>, Error> {
        Ok(body)
    }
    /// `None` relays the upstream bytes untouched, which is right for every host that already
    /// speaks Anthropic SSE. A host on another wire returns the decoder that lifts its frames
    /// into Anthropic stream events, and the route re-encodes those as Anthropic SSE.
    fn stream_decoder(&self) -> Option<StreamDecoder> {
        None
    }
    /// What a host already speaking Anthropic SSE changes inside its events. Unlike a decoded
    /// stream, one that ends early is relayed as it ended, with no error event after it.
    fn stream_rewriter(&self) -> Option<StreamDecoder> {
        None
    }
    fn reported_cost(&self, _response: &MessagesResponse) -> Option<serde_json::Number> {
        None
    }
    fn retries_without_native_output(
        &self,
        _status: u16,
        _error_text: &str,
        _request_body: &Value,
        _model: &str,
    ) -> bool {
        false
    }
    fn retry_after_http_error(
        &self,
        _status: u16,
        _error_text: &str,
        _request_body: &Value,
        _context: &MessagesTransformContext,
    ) -> Option<RetriedRequest> {
        None
    }
}

/// A Messages provider config: its endpoint, auth, dialect and reply. Every type that implements
/// the four parts is one.
pub trait BaseMessagesConfig:
    MessagesEndpoint + MessagesAuth + MessagesDialect + MessagesReply + Sync
{
}

impl<T: MessagesEndpoint + MessagesAuth + MessagesDialect + MessagesReply + Sync> BaseMessagesConfig
    for T
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_llm::auth::AuthScheme;
    use rstest::rstest;

    struct DefaultsConfig;

    impl MessagesEndpoint for DefaultsConfig {
        fn get_complete_url(
            &self,
            _api_base: Option<&str>,
            _model: &str,
            _litellm_params: &LitellmParams,
            _stream: bool,
            _env_lookup: &dyn Fn(&str) -> Option<String>,
        ) -> Result<String, Error> {
            Ok(String::new())
        }
    }

    impl MessagesAuth for DefaultsConfig {
        fn secret_names(&self) -> &'static [&'static str] {
            &[]
        }

        fn validate_environment(
            &self,
            headers: Headers,
            _api_key: Option<&str>,
            _model: &str,
            _optional_params: &MessagesOptionalParams,
            _litellm_params: &LitellmParams,
            _env_lookup: &dyn Fn(&str) -> Option<String>,
        ) -> Result<ValidatedEnvironment, Error> {
            Ok(ValidatedEnvironment {
                headers,
                auth: AuthScheme::Forwarded,
            })
        }
    }

    impl MessagesDialect for DefaultsConfig {}

    impl MessagesReply for DefaultsConfig {}

    #[test]
    fn default_request_headers_are_the_given_headers() {
        let request: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "claude",
            "max_tokens": 16,
            "speed": "fast",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(
            DefaultsConfig.request_headers(headers(&[("x-api-key", "sk")]), &request),
            headers(&[("x-api-key", "sk")])
        );
    }

    #[rstest]
    fn default_shaping_preserves_provider_policy_inputs(
        #[values(false, true)] reasoning_auto_summary: bool,
        #[values(false, true)] presanitized: bool,
        #[values(false, true)] drops_unsupported_params: bool,
    ) {
        let request: MessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "metadata": {"user_id": 7, "extra": "keep"},
            "thinking": {"type": "enabled", "budget_tokens": 64},
            "messages": [{"role": "system", "content": "context"}]
        }))
        .unwrap();
        assert_eq!(
            DefaultsConfig.shape_request(
                request.clone(),
                MessagesShapeOptions {
                    reasoning_auto_summary,
                    presanitized,
                    drops_unsupported_params,
                }
            ),
            Ok(request)
        );
        assert_eq!(
            DefaultsConfig.default_headers(),
            &[("content-type", "application/json")]
        );
    }

    fn headers(pairs: &[(&str, &str)]) -> Headers {
        pairs
            .iter()
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect()
    }
}
