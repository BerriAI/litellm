mod common_utils;
mod constants;
mod encoding;
mod handler;
mod host_responder;
mod host_services;
mod interrupted;
mod pre_request;
mod pricing;
mod reads;
mod relay;
mod request;
pub mod route;
mod safeguards;
mod transport;
mod types;
mod unserved_fields;
mod usage;
mod workload_identity;

use futures_util::FutureExt;
use litellm_auth::AuthServices;
use litellm_core_utils::get_llm_provider_logic::LlmProviders;
use litellm_host::interceptors::Interceptors;
use litellm_inference::context::CallContext;
use litellm_inference::outbound::ExchangeObserver;
use litellm_inference::provider::resolve_llm_provider;
use litellm_llms_types::recognized::Recognized;
use litellm_secrets::source::SecretSource;
use std::sync::Arc;

use crate::common_utils::{deployment_provider, messages_provider};

pub use common_utils::merge_messages_header_sources;
pub use encoding::DecodingError;
pub use host_responder::HostResponder;
pub use host_services::{
    CacheCall, MessagesHostCall, MessagesHostServices, SafeguardsCall, Sent, SentBody,
    TransportCall,
};
pub use interrupted::OutputCount;
pub use litellm_inference::Error;
pub use pre_request::PreRequestHooks;
pub use pricing::{PricedCall, Pricing, PricingIdentity, billable_tier, price_call};
pub use safeguards::Safeguards;
pub use transport::{
    Delivered, Transport, TransportRequest, TransportResponse, UnencodableHeader, UnsendableUrl,
};
pub use types::{
    DeploymentPassthrough, MessagesBody, MessagesCall, MessagesCallResponse, MessagesSettings,
    MessagesShaping, VertexShaping, litellm_params, messages_body,
};
pub use usage::{Unpriced, detect_unpriced, searches};
pub use workload_identity::WorkloadIdentity;

#[derive(Clone)]
pub struct MessagesRoute {
    http: litellm_http::Client,
    auth: Arc<AuthServices>,
    secrets: Arc<dyn SecretSource>,
    cache: Option<litellm_cache_response::ScopedCache>,
    workload_identity: Option<Arc<dyn WorkloadIdentity>>,
    auth_hosts: litellm_llms::base_llm::auth::AuthHosts,
    transport: Option<Arc<dyn Transport>>,
    pre_request_hooks: Option<Arc<dyn PreRequestHooks>>,
    safeguards: Option<Arc<dyn Safeguards>>,
    host_responder: Option<Arc<dyn HostResponder>>,
    pricing: Option<Arc<dyn Pricing>>,
    exchanges: Option<Arc<dyn ExchangeObserver>>,
    host_services: MessagesHostServices,
}

impl MessagesRoute {
    pub fn new(
        http: litellm_http::Client,
        auth: Arc<AuthServices>,
        secrets: Arc<dyn SecretSource>,
    ) -> Self {
        Self {
            http,
            auth,
            secrets,
            cache: None,
            workload_identity: None,
            auth_hosts: Default::default(),
            transport: None,
            pre_request_hooks: None,
            safeguards: None,
            host_responder: None,
            pricing: None,
            exchanges: None,
            host_services: MessagesHostServices::default(),
        }
    }

    #[must_use]
    pub fn with_workload_identity(self, workload_identity: Arc<dyn WorkloadIdentity>) -> Self {
        Self {
            workload_identity: Some(workload_identity),
            ..self
        }
    }

    #[must_use]
    pub fn with_azure_ad_token_hosts(
        self,
        hosts: litellm_llms::base_llm::auth::AzureAdTokenHosts,
    ) -> Self {
        Self {
            auth_hosts: litellm_llms::base_llm::auth::AuthHosts {
                azure_ad_tokens: hosts,
                ..self.auth_hosts
            },
            ..self
        }
    }

    #[must_use]
    pub fn with_host_logins(
        self,
        logins: Arc<dyn litellm_llms::base_llm::auth::HostLogins>,
    ) -> Self {
        Self {
            auth_hosts: litellm_llms::base_llm::auth::AuthHosts {
                logins: Some(logins),
                ..self.auth_hosts
            },
            ..self
        }
    }

    #[must_use]
    pub fn with_transport(self, transport: Arc<dyn Transport>) -> Self {
        Self {
            transport: Some(transport),
            ..self
        }
    }

    #[must_use]
    pub fn with_pre_request_hooks(self, hooks: Arc<dyn PreRequestHooks>) -> Self {
        Self {
            pre_request_hooks: Some(hooks),
            ..self
        }
    }

    #[must_use]
    pub fn with_safeguards(self, safeguards: Arc<dyn Safeguards>) -> Self {
        Self {
            safeguards: Some(safeguards),
            ..self
        }
    }

    #[must_use]
    pub fn with_host_responder(self, host_responder: Arc<dyn HostResponder>) -> Self {
        Self {
            host_responder: Some(host_responder),
            ..self
        }
    }

    /// Prices each call that carries a pricing identity, see [`PricingIdentity`]
    #[must_use]
    pub fn with_pricing(self, pricing: Arc<dyn Pricing>) -> Self {
        Self {
            pricing: Some(pricing),
            ..self
        }
    }

    /// Tells `exchanges` how long each HTTP exchange the route makes with a provider took.
    #[must_use]
    pub fn with_exchange_observer(self, exchanges: Arc<dyn ExchangeObserver>) -> Self {
        Self {
            exchanges: Some(exchanges),
            ..self
        }
    }

    /// The services the host answers for each call the route's machine runs.
    #[must_use]
    pub fn with_host_services(self, host_services: MessagesHostServices) -> Self {
        Self {
            host_services,
            ..self
        }
    }

    #[must_use]
    pub fn with_cache(self, cache: litellm_cache_response::ScopedCache) -> Self {
        Self {
            cache: Some(cache),
            ..self
        }
    }

    pub async fn execute(
        &self,
        call: MessagesCall,
        interceptors: &impl litellm_host::interceptors::Interceptors<Error>,
        options: impl Into<litellm_inference::CallOptions>,
    ) -> Result<MessagesCallResponse, Error> {
        let context = CallContext::new(interceptors, options.into());
        litellm_host::lifecycle::observe_call(context.observers.clone(), self.run(call, context))
            .await
    }

    #[tracing::instrument(name = "litellm.route", skip_all, fields(
        route = "messages",
        model = %call.body.model,
        provider,
        resolved_model,
        stream = call.body.params.streams(),
        outcome
    ))]
    async fn run(
        &self,
        call: MessagesCall,
        context: CallContext<'_, impl Interceptors<Error>>,
    ) -> Result<MessagesCallResponse, Error> {
        litellm_inference::diagnostic::call(async {
            let call = unserved_fields::settle(call)?;
            let requested_stream = call.body.params.streams();
            let client_streams = call.body.params.stream == Some(Recognized::Known(true));
            let call = match &self.pre_request_hooks {
                None => call,
                Some(hooks) => {
                    let ResolvedProvider { config, model, .. } = Self::provider(&call)?;
                    if let Some(output) =
                        handler::lookup_cached_response(self, config, &model, &context).await?
                    {
                        return Ok(output);
                    }
                    unserved_fields::settle(hooks.run(call).await?)?
                }
            };
            let ResolvedProvider {
                config,
                model,
                provider,
            } = Self::provider(&call)?;
            litellm_inference::diagnostic::record_provider(&model, provider);
            if self.pre_request_hooks.is_none()
                && let Some(output) =
                    handler::lookup_cached_response(self, config, &model, &context).await?
            {
                return Ok(output);
            }
            if let Some(host_responder) = self
                .host_responder
                .as_deref()
                .filter(|_| call.shaping.settings.intercepted)
                && host_responder.intercept(requested_stream).await?
            {
                return handler::deliver_response(self, config, model, requested_stream, &context)
                    .await;
            }
            if let Some(mock) = call.shaping.settings.mock_response {
                return Ok(handler::respond_with_mock(
                    self,
                    config,
                    model,
                    &context,
                    mock,
                    requested_stream,
                )
                .await);
            }
            if let Some(host_responder) = self
                .host_responder
                .as_deref()
                .filter(|_| call.shaping.settings.mcp_gateway)
            {
                let stream = call.body.params.streams();
                return handler::respond_through_host(
                    self,
                    host_responder,
                    config,
                    model,
                    stream,
                    &context,
                )
                .await;
            }
            let secrets = self.secrets.resolve(config.config().secret_names()).await?;
            handler::execute(self, config, model, call, secrets, client_streams, &context)
                .boxed()
                .await
        })
        .await
    }

    fn provider(call: &MessagesCall) -> Result<ResolvedProvider, Error> {
        let provider = resolve_llm_provider(
            &call.body.model,
            call.custom_llm_provider.as_deref(),
            "messages",
        )?;
        let config = match call.shaping.settings.deployment_passthrough {
            Some(passthrough) => deployment_provider(provider.provider, passthrough),
            None => messages_provider(provider.provider, provider.model).ok_or_else(|| {
                Error::InvalidProvider(<&str>::from(provider.provider).to_string())
            })?,
        };
        Ok(ResolvedProvider {
            config,
            model: provider.model.to_owned(),
            provider: <&'static str>::from(provider.provider),
        })
    }
}

struct ResolvedProvider {
    config: common_utils::MessagesProvider,
    model: String,
    provider: &'static str,
}

/// Whether this route serves `model` of `custom_llm_provider` itself, as Python's
/// `get_provider_anthropic_messages_config` decides: every Anthropic model, and elsewhere only the
/// Claude models a provider serves through the Messages API. Python translates any other model.
pub fn serves(model: &str, custom_llm_provider: Option<&str>) -> bool {
    resolve_llm_provider(model, custom_llm_provider, "messages")
        .ok()
        .and_then(|provider| messages_provider(provider.provider, provider.model))
        .is_some()
}

/// Whether `custom_llm_provider` filters the caller's `anthropic-beta` values down to the ones it takes.
pub fn filters_beta_headers(model: &str, custom_llm_provider: Option<&str>) -> bool {
    resolve_llm_provider(model, custom_llm_provider, "messages")
        .ok()
        .and_then(|provider| messages_provider(provider.provider, provider.model))
        .is_some_and(|provider| provider.config().filters_beta_headers())
}

/// Whether Python's config for the call reads `litellm.api_key`, so a host that holds that key hands
/// it over.
pub fn reads_module_api_key(custom_llm_provider: &str, model: &str) -> bool {
    LlmProviders::try_from(custom_llm_provider)
        .ok()
        .and_then(|provider| messages_provider(provider, model))
        .is_some_and(|provider| provider.config().reads_module_api_key())
}

/// Whether `pricing` holds a price for `request` sent to `model` named and identified as the route names and
/// identifies it when it prices the answer. A call it holds none for is left `Deferred`. A request offering web search
/// needs a search price too, since a row without one leaves a call that searched `Deferred`
pub fn has_price(
    pricing: &dyn Pricing,
    model: &str,
    custom_llm_provider: Option<&str>,
    identity: PricingIdentity,
    request: &serde_json::Map<String, serde_json::Value>,
) -> bool {
    let Some((provider, model)) = resolve_llm_provider(model, custom_llm_provider, "messages")
        .ok()
        .and_then(|resolved| {
            Some((
                messages_provider(resolved.provider, resolved.model)?,
                resolved.model,
            ))
        })
    else {
        return false;
    };
    let one_token = litellm_cost::query::Modalities {
        text: 1,
        ..litellm_cost::query::Modalities::default()
    };
    pricing
        .price(&PricedCall {
            provider: provider.as_str().to_owned(),
            request_model: provider.config().logged_model(model),
            response_model: None,
            identity,
            usage: litellm_cost::query::TokenUsage {
                prompt_tokens: 1,
                input: one_token,
                output: one_token,
                web_search: usage::searches(request).then_some(litellm_cost::query::WebSearchUse {
                    requests: 1,
                    context: None,
                }),
                ..litellm_cost::query::TokenUsage::default()
            },
            service_tier: None,
        })
        .is_some()
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    #[rstest]
    #[case::anthropic_any_model("anthropic/any-model", None, true)]
    #[case::vertex_claude("vertex_ai/claude-opus-5-5", None, true)]
    #[case::vertex_gemini("vertex_ai/gemini-3-pro", None, false)]
    #[case::bedrock_invoke_claude("bedrock/us.anthropic.claude-opus-5-5-v1:0", None, true)]
    #[case::bedrock_converse_claude("bedrock/converse/anthropic.claude-opus-5-5-v1:0", None, false)]
    #[case::bedrock_nova("bedrock/amazon.nova-pro-v1:0", None, false)]
    #[case::mantle_claude("bedrock_mantle/anthropic.claude-opus-5-5", None, true)]
    #[case::mantle_gpt("bedrock_mantle/openai.gpt-oss-120b", None, false)]
    #[case::azure_ai_claude("azure_ai/claude-haiku-5-5", None, true)]
    #[case::azure_ai_gpt("azure_ai/gpt-5.5", None, false)]
    #[case::provider_named_beside_a_bare_model("claude-opus-5-5", Some("vertex_ai"), true)]
    #[case::registry_host("aiand/any-model", None, true)]
    #[case::registry_host_listing_the_model("hostinger_router/claude-sonnet-5", None, true)]
    #[case::registry_host_not_listing_the_model("hostinger_router/gpt-5.2", None, false)]
    #[case::unknown_provider("nowhere/claude-opus-5-5", None, false)]
    fn serves_only_what_python_sends_to_the_native_route(
        #[case] model: &str,
        #[case] custom_llm_provider: Option<&str>,
        #[case] served: bool,
    ) {
        assert_eq!(super::serves(model, custom_llm_provider), served);
    }

    #[rstest]
    #[case::anthropic("claude-opus-5-5", Some("anthropic"), false)]
    #[case::azure_ai("azure_ai/claude-opus-5-5", None, true)]
    #[case::bedrock_invoke("bedrock/anthropic.claude-opus-5-5-v1:0", None, true)]
    #[case::bedrock_claude_platform("bedrock/claude_platform/claude-opus-5-5", None, false)]
    #[case::bedrock_mantle_route("bedrock/mantle/anthropic.claude-opus-5-5", None, false)]
    #[case::bedrock_mantle("bedrock_mantle/anthropic.claude-opus-5-5", None, false)]
    #[case::vertex_ai("vertex_ai/claude-opus-5-5", None, true)]
    #[case::deepseek("deepseek/deepseek-chat", None, true)]
    #[case::anthropic_google_cloud("anthropic_google_cloud/claude-opus-5-5", None, false)]
    #[case::bigmodel("bigmodel/glm-5", None, false)]
    #[case::dashscope("dashscope/qwen-flash", None, true)]
    #[case::databricks("databricks/databricks-claude-sonnet-4-5", None, true)]
    #[case::opencode_go("opencode_go/minimax-m3", None, false)]
    #[case::github_copilot("github_copilot/claude-opus-5.5", None, false)]
    #[case::registry_host("aiand/any-model", None, false)]
    #[case::edenai("edenai/anthropic/claude-opus-5-5", None, false)]
    #[case::a_model_the_route_does_not_serve("openai/gpt-5.5", None, false)]
    fn a_provider_that_takes_only_listed_betas_filters_them(
        #[case] model: &str,
        #[case] custom_llm_provider: Option<&str>,
        #[case] expected: bool,
    ) {
        assert_eq!(
            super::filters_beta_headers(model, custom_llm_provider),
            expected
        );
    }

    #[rstest]
    #[case::registry_host("aiand", "any-model", true)]
    #[case::registry_host_not_listing_the_model("hostinger_router", "gpt-5.2", false)]
    #[case::minimax("minimax", "MiniMax-M2.1", true)]
    #[case::tencent("tencent", "hy3", true)]
    #[case::edenai("edenai", "openai/gpt-5", true)]
    #[case::dashscope("dashscope", "qwen-flash", true)]
    #[case::opencode_go("opencode_go", "minimax-m3", false)]
    #[case::deepseek("deepseek", "deepseek-chat", true)]
    #[case::databricks("databricks", "databricks-claude-sonnet-4-5", false)]
    #[case::anthropic("anthropic", "claude-opus-5-5", false)]
    #[case::unknown_provider("nowhere", "claude-opus-5-5", false)]
    fn only_configs_that_fall_back_to_the_module_key_read_it(
        #[case] provider: &str,
        #[case] model: &str,
        #[case] reads: bool,
    ) {
        assert_eq!(super::reads_module_api_key(provider, model), reads);
    }

    struct PricesOnly(&'static str, &'static str);

    impl super::Pricing for PricesOnly {
        fn price(&self, call: &super::PricedCall) -> Option<litellm_cost::receipt::Receipt> {
            (call.provider == self.0 && call.request_model == self.1)
                .then(|| litellm_cost::receipt::Receipt::of_total(0.0))
        }
    }

    #[rstest]
    #[case::a_model_the_table_prices("anthropic/claude-opus-5-5", None, true)]
    #[case::a_provider_named_beside_the_model("claude-opus-5-5", Some("anthropic"), true)]
    #[case::a_model_the_table_does_not_price("anthropic/claude-unlisted-9", None, false)]
    #[case::a_model_the_route_does_not_serve("openai/claude-opus-5-5", None, false)]
    fn a_model_is_priced_only_when_the_table_prices_it_as_the_route_names_it(
        #[case] model: &str,
        #[case] custom_llm_provider: Option<&str>,
        #[case] expected: bool,
    ) {
        let pricing = PricesOnly("anthropic", "claude-opus-5-5");

        assert_eq!(
            super::has_price(
                &pricing,
                model,
                custom_llm_provider,
                super::PricingIdentity::default(),
                &serde_json::Map::new()
            ),
            expected
        );
    }

    struct PricesNoSearch;

    impl super::Pricing for PricesNoSearch {
        fn price(&self, call: &super::PricedCall) -> Option<litellm_cost::receipt::Receipt> {
            call.usage
                .web_search
                .is_none()
                .then(|| litellm_cost::receipt::Receipt::of_total(0.0))
        }
    }

    #[rstest]
    #[case::no_tools(json!({}), true)]
    #[case::a_tool_the_caller_runs(json!({"tools": [{"name": "get_weather", "input_schema": {"type": "object"}}]}), true)]
    #[case::a_server_tool_priced_by_its_tokens(json!({"tools": [{"type": "web_fetch_20250910", "name": "web_fetch"}]}), true)]
    #[case::web_search(json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}), false)]
    #[case::a_later_web_search_beside_other_tools(
        json!({"tools": [{"name": "get_weather", "input_schema": {"type": "object"}}, {"type": "web_search_20260318", "name": "web_search"}]}),
        false
    )]
    fn a_request_offering_web_search_is_priced_only_where_its_searches_are(
        #[case] request: serde_json::Value,
        #[case] expected: bool,
    ) {
        assert_eq!(
            super::has_price(
                &PricesNoSearch,
                "anthropic/claude-haiku-4-5",
                None,
                super::PricingIdentity::default(),
                request.as_object().unwrap()
            ),
            expected
        );
    }
}
