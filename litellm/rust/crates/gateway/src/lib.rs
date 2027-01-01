mod admit;
mod boot;
mod callbacks;
mod config_sync;
mod cost_map;
mod db;
mod error;
mod gateway_requests;
mod health;
pub mod host;
mod license;
mod live;
mod mcp_servers;
pub mod middleware;
mod periodic;
mod prompt_estimate;
mod redis;
mod reload;
mod resources;
mod services;
mod state;
mod stored;
#[cfg(test)]
mod test_support;
pub use admit::{
    Admit, Companion, Enforcement, PythonEnforced, PythonEnforcedSettings, Reason, Refused,
};
pub use callbacks::{
    Callbacks, Registered, Unregistrable,
    budget_check::BudgetCheck,
    budget_reservation::BudgetReserver,
    flushing::FlushSupervisor,
    model_capacity::{self, ModelCapacity},
    parallel_request_limiter::{self, KeyLimiter},
    prometheus::{self, Metrics},
    spend_log::{SpendLog, SpendLogs},
    standard_logging,
};
pub use cost_map::CostMapRefresh;
pub use error::Error;
pub use gateway_requests::{Category, GatewayRequests};
pub use host::auth::JwtIo;
pub use live::{Live, Served};
pub use mcp_servers::McpServers;
pub use periodic::PeriodicJob;
pub use redis::RedisClients;
pub use reload::{Poller, Source, reload_every};
pub use resources::Resources;
pub use state::AppState;
pub use stored::{Loaded, StoredConfig};

/// The gateway served through the Rust host.
pub type Gateway = litellm_gateway_inference::Gateway<host::RustHost>;

use std::{path::Path, sync::Arc};

use axum::Router;

use litellm_callbacks_prometheus::services::Services;
use litellm_config::{Config, Environment};
use litellm_cost::adjust::{CostConfig, Discounts};
use litellm_env::{Lookup, ProcessEnvironment};
use litellm_gateway_inference::RoutingCache;
use litellm_http::{
    ClientVariant, HttpClientPool, HttpSettings, HttpSettingsLayer, Resolution,
    media::PublicDnsResolver,
};
use litellm_model_catalog::{BUNDLED_REGISTRY, Catalog};
use litellm_redis_store::{Remote, active_teams::ActiveTeams, rate_limits::RateLimits};
use litellm_router_core::registry::DeploymentFilter;
use litellm_secrets::{OidcResolver, SecretManagerState, SecretResolver};

use crate::services::ProviderCalls;

/// The config at `path`, its `os.environ/` references read from the process environment, with
/// the config the proxy stores in its database layered in when `store_model_in_db` is on.
pub async fn load_config(path: impl AsRef<Path>) -> Result<Loaded, Error> {
    let pool = HttpClientPool::new(Arc::new(PublicDnsResolver));
    let lookup = |name: &str| std::env::var(name).ok();
    let settings = HttpSettings::from_layers([HttpSettingsLayer::from_environment(&lookup)]);
    let client = pool.client(&Resolution::from(&settings).config, ClientVariant::Provider)?;
    Box::pin(stored::load(
        path.as_ref(),
        Arc::new(move || environment_secrets(Arc::new(ProcessEnvironment), client.clone())),
    ))
    .await
}

pub(crate) fn environment_secrets(
    environment: Arc<dyn Lookup + Send + Sync>,
    client: litellm_http::Client,
) -> SecretResolver {
    SecretResolver::new_python_compatible(
        Arc::new(SecretManagerState::default()),
        environment,
        OidcResolver::new(client),
    )
}

/// The inference routes of a config, and the limiter that counts their calls against each key's
/// own limits.
pub struct Inference {
    pub gateway: Arc<Gateway>,
    pub key_limiter: Arc<KeyLimiter>,
}

/// Whether a license is set at all is all the proxy asks before it honors a reserved priority.
const LICENSE: &str = "LITELLM_LICENSE";
/// The version of the Python proxy the gateway runs in front of, set by its supervisor.
const VERSION: &str = "LITELLM_FORWARD_VERSION";

/// The inference routes of `config` with the callbacks the gateway runs around their calls, in
/// the order the proxy runs them: with a `spend_log`, the caller's budget checks first, as Python
/// runs them while it authenticates, then the config's `callbacks` in the order it names them, of
/// which only the dynamic rate limiter and `s3_v2` are built, then the proxy's own key limiter. The
/// keys' limits and the model groups'
/// capacity are counted in `redis`'s coordination client when there is one, and in this process's
/// memory otherwise. `variables` holds the config's `environment_variables` in front of the
/// process's, as the limiter reads its window from them on every call. With a `spend_log`, the
/// proxy's spend log callback runs last and writes each served call's row to the database.
pub async fn build_inference(
    config: &Config,
    variables: &Environment,
    resources: &Resources,
    routing: RoutingCache,
    redis: &RedisClients,
    spend_log: Option<&SpendLog>,
) -> Result<Inference, Error> {
    let counters = parallel_request_limiter::counters(redis.coordination.clone());
    inference_over(
        config,
        variables,
        resources,
        routing,
        redis,
        counters,
        spend_log,
        &FlushSupervisor::default(),
        None,
        None,
    )
    .await
}

/// [`build_inference`] over the routing state and the limiters' counters a previous config's
/// inference counted in, and its spend log callback, so a new config keeps its cooldowns, rate
/// limit windows and queued spend logs. A batching callback this config registers is flushed by
/// `flushes`, which keeps its sink for the next config that builds the same one. `metrics`, kept
/// for the life of the process, records each call when the config names the Prometheus logger.
#[expect(
    clippy::too_many_arguments,
    reason = "what a new config keeps of the previous one"
)]
pub(crate) async fn inference_over(
    config: &Config,
    variables: &Environment,
    resources: &Resources,
    routing: impl Into<Arc<RoutingCache>>,
    redis: &RedisClients,
    counters: Arc<RateLimits>,
    spend_log: Option<&SpendLog>,
    flushes: &FlushSupervisor,
    metrics: Option<&Arc<Metrics>>,
    services: Option<Arc<Services>>,
) -> Result<Inference, Error> {
    let catalog = Catalog::parse(BUNDLED_REGISTRY)?.value;
    let router = boot::router(config).await?;
    let deployments = router.registry().deployments(&DeploymentFilter::default());
    let windows = host::ContextWindows::read(&catalog, &deployments).await;
    let free = Arc::new(host::FreeModels::read(&catalog, &router.registry()).await);
    let limits = parallel_request_limiter::Settings::read(config, variables);
    let key_limiter = KeyLimiter::new(limits, counters.clone(), router.clone());
    let licensed = resources.environment.get(LICENSE).is_some();
    let model_capacity = model_capacity::Settings::read(config, limits, licensed).map(|read| {
        let active = ActiveTeams::new(redis.coordination.clone().map(|client| Remote {
            client,
            default_ttl: parallel_request_limiter::REDIS_DEFAULT_TTL,
        }));
        ModelCapacity::new(read, counters, active, router.clone())
    });
    let budget_check = spend_log.map(|spend_log| spend_log.budget_check(free.clone()));
    let is_reservation_enabled = !config.general_settings.disable_budget_reservation;
    let budget_reserver = match spend_log.filter(|_| is_reservation_enabled) {
        Some(spend_log) => {
            let prices = Arc::new(host::HoldPrices::read(&catalog, &router.registry()).await);
            Some(spend_log.budget_reserver(
                free,
                prices,
                boot::request_timeout(&config.litellm_settings),
            ))
        }
        None => None,
    };
    let s3_log = callbacks::s3_log::build(config, resources, variables, flushes).await?;
    let configured = in_config_order(
        config,
        model_capacity
            .iter()
            .map(|capacity| {
                (
                    litellm_callbacks_model_capacity::NAME,
                    capacity.to_registered(),
                )
            })
            .chain(s3_log.map(|s3_log| (litellm_callbacks_s3_log::NAME, s3_log)))
            .chain(
                metrics
                    .filter(|_| {
                        callbacks::registration::PROMETHEUS.count_served_spellings(config) > 0
                    })
                    .map(|metrics| {
                        (
                            prometheus::NAME,
                            metrics.to_registered(router.clone(), config),
                        )
                    }),
            )
            .collect(),
    );
    let callbacks = Callbacks::new(
        budget_check
            .iter()
            .map(BudgetCheck::to_registered)
            .chain(budget_reserver.iter().map(BudgetReserver::to_registered))
            .map(Registered::as_python_auth_check)
            .chain(configured)
            .chain([key_limiter.to_registered()])
            .chain(spend_log.map(SpendLog::to_registered))
            .collect(),
    )?
    .logging_over(router.clone(), resources.environment.get(VERSION))
    .recording_into(services.clone());
    let gateway = Gateway::new(
        resources.core.clone(),
        resources.http.clone(),
        resources.secrets.clone(),
        router,
        boot::configured(&config.litellm_settings, variables),
        routing,
        host::RustHost::new(Arc::new(callbacks), Arc::new(windows)),
    )?
    .with_body_check(litellm_gateway_inference::BodyCheck::new(
        &config.general_settings,
    ))
    .with_use_x_forwarded_for(config.general_settings.use_x_forwarded_for)
    .with_forward_client_headers_to_llm_api(
        config.general_settings.forward_client_headers_to_llm_api == Some(true),
    )
    .with_max_base64_length_for_logging(variables.max_base64_length_for_logging)
    .with_cost_config(CostConfig {
        discounts: Discounts::new(config.litellm_settings.cost_discount_config.iter().cloned()),
        ..CostConfig::default()
    });
    let gateway = match redis::response_caching(config, redis) {
        Some(caching) => gateway.with_cache(caching),
        None => gateway,
    };
    let gateway = match services {
        Some(services) => gateway.with_exchange_observer(Arc::new(ProviderCalls { services })),
        None => gateway,
    };
    Ok(Inference {
        gateway: Arc::new(gateway),
        key_limiter,
    })
}

/// The config's callbacks the gateway built, each by its name, in the order `callbacks` names
/// them, as `litellm.callbacks` holds them.
fn in_config_order(config: &Config, mut built: Vec<(&str, Registered)>) -> Vec<Registered> {
    let named: Vec<&str> = config
        .litellm_settings
        .callbacks
        .iter()
        .flatten()
        .filter_map(litellm_config::Value::as_str)
        .collect();
    built.sort_by_key(|(name, _)| named.iter().position(|named| named == name));
    built
        .into_iter()
        .map(|(_, registered)| registered)
        .collect()
}

pub fn install_crypto_provider() {
    if rustls::crypto::CryptoProvider::get_default().is_none() {
        let _ = process_crypto_provider().install_default();
    }
}

#[cfg(feature = "fips")]
fn process_crypto_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::default_fips_provider()
}

#[cfg(not(feature = "fips"))]
fn process_crypto_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::aws_lc_rs::default_provider()
}

pub fn router(state: AppState, config: &Config) -> Router {
    let inference = middleware::rate_limited(
        litellm_gateway_inference::router(state.inference.clone()),
        state.key_limiter.clone(),
        state.inference.clone(),
    )
    .route_layer(axum::middleware::from_fn_with_state(
        state.auth(config),
        middleware::authenticate,
    ));
    let inference = middleware::add_allowlist_layer(
        inference,
        middleware::request_allowlist::Settings::from_general(&config.general_settings),
    );
    let metrics = (callbacks::registration::PROMETHEUS.count_served_spellings(config) > 0)
        .then(|| prometheus::router(state.metrics.clone(), state.auth(config), config));
    let app = middleware::inference(inference).merge(health::router(state));
    match metrics {
        Some(metrics) => app.merge(metrics),
        None => app,
    }
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use litellm_gateway_auth::Authenticated;
    use litellm_gateway_auth_core::{Affiliation, Caller, Credential, Token, record::Budget};
    use litellm_gateway_inference::{
        CallHooks, HookError, Host, RouterTiers,
        record::{self, CallRecord},
    };
    use rstest::rstest;
    use serde_json::{Map, Value, json};

    use super::*;
    use crate::{
        callbacks::parallel_request_limiter::KeyLimits,
        host::{Key, auth::keys::Held},
    };

    const TOKEN: &str = "sk-spent";
    const MAX_BUDGET: f64 = 10.0;

    /// A caller whose key's row holds its whole budget and whose key allows no request a minute
    /// is refused by the budget check, before the key limiter counts the call.
    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_caller_over_its_budget_and_its_rate_limit_is_refused_over_its_budget() {
        let held = Held::holding(
            TOKEN,
            json!({"spend": MAX_BUDGET, "max_budget": MAX_BUDGET}),
        )
        .await;
        let config = Config::default();
        let spend_log = SpendLog::start(
            &held.database(),
            &RedisClients::default(),
            &Environment::default(),
            std::time::Duration::from_secs(10),
            crate::host::auth::keys::memory_cache(),
            litellm_config::SpendSettings::default(),
        );
        let inference = build_inference(
            &config,
            &Environment::default(),
            &Resources::build(&config).unwrap(),
            RoutingCache::new(None, RouterTiers::default()),
            &RedisClients::default(),
            Some(&spend_log),
        )
        .await
        .unwrap();
        let hash = Token::new(TOKEN).hash().to_string();
        let caller = Authenticated::from(Caller {
            credential: Credential::Key {
                key: Key::from_hash(&hash, Some("spent"))
                    .with_budget(Budget {
                        max: Some(MAX_BUDGET),
                        spend: 0.0,
                    })
                    .with_limits(KeyLimits {
                        rpm: Some(0),
                        ..KeyLimits::default()
                    }),
                via: litellm_gateway_auth_core::Via::OwnToken,
            },
            affiliation: Affiliation::nobody(),
            end_user: None,
        });
        let body: Map<String, Value> = Map::from_iter([("model".to_owned(), json!("held-model"))]);

        let refused = record::scope(CallRecord::new(), async {
            let call = inference.gateway.host().hooks(&caller);
            match call.pre_call(body).await {
                Ok(_) => None,
                Err(HookError::Refused(refusal)) => Some((refusal.status, refusal.message)),
                Err(HookError::Failed(error)) => panic!("the call failed: {error}"),
            }
        })
        .await;

        assert_eq!(
            (
                refused,
                inference
                    .key_limiter
                    .local_counter_value("requests", "api_key", &hash)
            ),
            (
                Some((
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "Budget has been exceeded! Key=spent Current cost: 10.0, Max budget: 10.0"
                        .to_owned()
                )),
                None
            )
        );
    }
}
