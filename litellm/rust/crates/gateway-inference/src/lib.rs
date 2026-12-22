//! The proxy's inference endpoints as an axum [`Router`] a server mounts.
//!
//! Authentication is the mounting server's layer; this crate routes a public model name through
//! `litellm-router-core` (pick, retries, fallbacks, cooldowns), runs the core route on each
//! attempt, and tells the host's callback hooks what happened to the call (`hooks.rs`).

mod base_model_billing;
mod caching;
mod checked;
pub mod client_headers;
pub mod decisions;
mod decisions_error;
mod error;
mod group_usage;
mod headers;
mod hooks;
pub mod messages;
mod model_restamp;
mod observed_stream;
mod ocr;
mod pricing;
mod rate_limited;
pub mod record;
mod request;
mod route_call_type;
pub mod routing;
mod routing_cache;
mod serve;
mod stream_event;
mod stream_hold;
mod stream_outcome;
#[cfg(test)]
mod test_support;
mod worker_outcomes;

use std::sync::Arc;

use arc_swap::ArcSwap;
use axum::{Router, routing::post};
use litellm_cost::adjust::CostConfig;
use litellm_http::{
    ClientVariant, HttpClientConfig,
    media::{MediaFetcher, UrlPolicy},
};
use litellm_inference::resources::CoreResources;
use litellm_inference_decisions::DecisionsRoute;
use litellm_inference_messages::{MessagesRoute, MessagesSettings};
use litellm_inference_ocr::OcrRoute;
use litellm_llms::base_llm::ocr::{handler::OcrClient, settings::OcrSettings};
use litellm_model_catalog::CostMap;
use litellm_secrets::source::SecretSource;

pub use caching::ResponseCaching;
pub use checked::{BodyCheck, Checked};
pub use error::{BodyError, Ended, Error};
pub use group_usage::{GroupLimits, group_limits};
pub use headers::{ExposedHeader, RefusedBeforeHandler};
pub use hooks::{CallHooks, Charge, Ending, HookError, Refusal, ServedCall};
pub use litellm_redis_store::RouterTiers;
pub use litellm_standard_logging::CallType;
pub use pricing::base_model;
pub use rate_limited::{RateLimited, refused_before_body};
pub use request::{JsonObject, MAX_BODY_BYTES, RequestId};
pub use route_call_type::call_type;
pub use routing::Host;
pub use routing_cache::RoutingCache;

pub struct Gateway<H> {
    host: H,
    cache: Option<ResponseCaching>,
    routing: Arc<RoutingCache>,
    /// The cost map every request reads. It starts as the bundled one.
    cost_map: Arc<ArcSwap<CostMap>>,
    /// What the messages route prices its calls with, over `cost_map`.
    pricing: Arc<pricing::CostMapPricing>,
    /// What `litellm_settings` sets for a messages call to any deployment.
    messages_settings: MessagesSettings,
    pub messages: MessagesRoute,
    pub ocr: OcrRoute,
    pub decisions: DecisionsRoute,
    pub router: litellm_router_core::Router,
    pub secrets: Arc<dyn SecretSource>,
    pub resources: CoreResources,
    pub http: HttpClientConfig,
    /// What the request body check reads besides the request.
    body_check: BodyCheck,
    /// `general_settings.use_x_forwarded_for`, which decides the requester address a call logs.
    use_x_forwarded_for: bool,
    /// `MAX_BASE64_LENGTH_FOR_LOGGING`, the longest base64 payload a call logs whole, 0 for no
    /// limit.
    max_base64_length_for_logging: usize,
    /// `general_settings.forward_client_headers_to_llm_api is True`, which sends the client
    /// headers [`client_headers::forwarded`] keeps on to the provider.
    forward_client_headers_to_llm_api: bool,
}

impl<H: Host> Gateway<H> {
    pub fn with_body_check(self, body_check: BodyCheck) -> Self {
        Self { body_check, ..self }
    }

    pub fn with_use_x_forwarded_for(self, use_x_forwarded_for: bool) -> Self {
        Self {
            use_x_forwarded_for,
            ..self
        }
    }

    pub fn with_forward_client_headers_to_llm_api(self, forward: bool) -> Self {
        Self {
            forward_client_headers_to_llm_api: forward,
            ..self
        }
    }

    /// The client headers a call sends on to every provider it tries, read of the headers as the
    /// client sent them.
    fn forwarded_client_headers(
        &self,
        parts: &axum::http::request::Parts,
    ) -> Option<serde_json::Map<String, serde_json::Value>> {
        self.forward_client_headers_to_llm_api
            .then(|| {
                client_headers::forwarded(
                    &record::as_sent(&parts.headers, &parts.extensions)
                        .map(|(name, value)| (name.clone(), value.clone()))
                        .collect(),
                )
            })
            .flatten()
    }

    /// `configured` being the `MAX_BASE64_LENGTH_FOR_LOGGING` the environment sets, its default
    /// when unset.
    pub fn with_max_base64_length_for_logging(self, configured: Option<u64>) -> Self {
        Self {
            max_base64_length_for_logging: configured.map_or(
                litellm_standard_logging::MAX_BASE64_LENGTH_FOR_LOGGING,
                |limit| usize::try_from(limit).unwrap_or(usize::MAX),
            ),
            ..self
        }
    }

    /// The config's discounts and margins, which adjust every call priced from now on.
    pub fn with_cost_config(self, config: CostConfig) -> Self {
        let pricing = Arc::new(pricing::CostMapPricing::new(self.cost_map.clone(), config));
        Self {
            messages: self.messages.with_pricing(pricing.clone()),
            decisions: self.decisions.with_pricing(pricing.clone()),
            pricing,
            ..self
        }
    }

    /// Tells `exchanges` how long each HTTP exchange a route makes with a provider took.
    pub fn with_exchange_observer(
        self,
        exchanges: Arc<dyn litellm_inference::outbound::ExchangeObserver>,
    ) -> Self {
        Self {
            messages: self.messages.with_exchange_observer(exchanges),
            ..self
        }
    }

    pub fn with_cache(self, cache: ResponseCaching) -> Self {
        Self {
            cache: Some(cache),
            ..self
        }
    }

    /// The deployments' routing state, which the host hands router-core.
    pub fn routing(&self) -> &RoutingCache {
        &self.routing
    }

    /// The routing state itself, so a gateway built for a new config keeps the cooldowns, usage and
    /// health this one counted.
    pub fn shared_routing(&self) -> Arc<RoutingCache> {
        self.routing.clone()
    }

    pub fn host(&self) -> &H {
        &self.host
    }

    /// The cost map a request reads, which stays the same one for as long as the request holds it.
    pub fn cost_map(&self) -> Arc<CostMap> {
        self.cost_map.load_full()
    }

    /// Whether the messages route prices `request` sent to `deployment` over the installed cost
    /// map, whichever region the deployment's secrets send it to. A call it does not price is left
    /// `Deferred`, so nothing charges its caller for it.
    pub fn prices(
        &self,
        deployment: &litellm_router_core::Deployment,
        request: &serde_json::Map<String, serde_json::Value>,
    ) -> bool {
        pricing::priced_wherever_served(
            self.pricing.as_ref(),
            deployment,
            self.cost_map().catalog(),
            request,
        )
    }

    /// Whether the Decisions route prices a call to `deployment` over the installed cost map, so a
    /// call it does not is left `Deferred` unless its provider reports what it cost.
    pub fn prices_decisions(&self, deployment: &litellm_router_core::Deployment) -> bool {
        let params = &deployment.params;
        pricing::identity(deployment, self.cost_map().catalog(), &|_| None).is_some_and(
            |identity| {
                litellm_inference_decisions::has_price(
                    self.pricing.as_ref(),
                    &params.model,
                    params.custom_llm_provider.as_deref(),
                    &identity,
                )
            },
        )
    }

    /// Has every request from now on read `cost_map`.
    pub fn install(&self, cost_map: CostMap) {
        self.cost_map.store(Arc::new(cost_map));
    }

    pub fn new(
        resources: CoreResources,
        http: HttpClientConfig,
        secrets: Arc<dyn SecretSource>,
        router: litellm_router_core::Router,
        messages_settings: MessagesSettings,
        routing: impl Into<Arc<RoutingCache>>,
        host: H,
    ) -> Result<Self, litellm_http::Error> {
        let provider = resources.pool.client(&http, ClientVariant::Provider)?;
        let auth = resources.auth.clone();
        let cost_map = Arc::new(ArcSwap::from_pointee(CostMap::from_bundled()));
        let pricing = Arc::new(pricing::CostMapPricing::new(
            cost_map.clone(),
            CostConfig::default(),
        ));
        Ok(Self {
            host,
            cache: None,
            routing: routing.into(),
            messages_settings,
            messages: MessagesRoute::new(provider.clone(), auth.clone(), secrets.clone())
                .with_pricing(pricing.clone()),
            cost_map,
            pricing: pricing.clone(),
            decisions: DecisionsRoute::new(
                provider.clone(),
                MediaFetcher::new(&resources.pool, &http, UrlPolicy::default())?,
                auth.clone(),
                secrets.clone(),
            )
            .with_pricing(pricing),
            ocr: OcrRoute::new(OcrClient::new(
                &resources.pool,
                &http,
                UrlPolicy::default(),
                auth,
                OcrSettings::default(),
                secrets.clone(),
            )?),
            router,
            secrets,
            resources,
            http,
            body_check: BodyCheck::new(&litellm_config::GeneralSettings::default()),
            use_x_forwarded_for: false,
            max_base64_length_for_logging: litellm_standard_logging::MAX_BASE64_LENGTH_FOR_LOGGING,
            forward_client_headers_to_llm_api: false,
        })
    }
}

pub fn router<H: Host>(gateway: Arc<Gateway<H>>) -> Router {
    Router::new()
        .route("/v1/messages", post(messages::create::<H>))
        .route("/ocr", post(ocr::create::<H>))
        .route("/v1/ocr", post(ocr::create::<H>))
        .route(
            "/decisions",
            post(decisions::create::<H, decisions::OpenAi>),
        )
        .route(
            "/v1/decisions",
            post(decisions::create::<H, decisions::OpenAi>),
        )
        .route(
            "/systemone",
            post(decisions::create::<H, decisions::SystemOne>),
        )
        .route(
            "/v1/systemone",
            post(decisions::create::<H, decisions::SystemOne>),
        )
        .layer(axum::extract::DefaultBodyLimit::max(
            request::MAX_BODY_BYTES,
        ))
        .layer(axum::middleware::from_fn_with_state(
            gateway.clone(),
            group_usage::apply_remaining_usage_headers::<H>,
        ))
        .layer(axum::middleware::from_fn(headers::render_response_headers))
        .layer(axum::middleware::from_fn_with_state(
            gateway.use_x_forwarded_for,
            record::scope_call_record,
        ))
        .with_state(gateway)
}
