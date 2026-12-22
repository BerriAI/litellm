use std::{
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use litellm_cache_memory::InMemoryCache;
use litellm_cache_redis::RedisCache;
use litellm_cache_response::{
    CacheEntry, ResponseCache, ResponseCacheCodec, ResponseCacheConfig, ResponseCacheService,
};
use litellm_callbacks_prometheus::services::Services;
use litellm_circuit_breaker::Config as BreakerConfig;
use litellm_config::{CacheMode, CacheSettings, Config, Environment, RedisSettings};
use litellm_env::Lookup;
use litellm_gateway_inference::{ResponseCaching, RoutingCache};
use litellm_http::ClientVariant;
use litellm_python_compat::{
    flags::{coerces_to_true, lower_is_true, redis_str_to_bool},
    number::seconds,
};
use litellm_redis_client::{RedisClient, RedisEvents};
use litellm_redis_connect::{HostServices, RedisHosts, TracingEvents};
use litellm_redis_resolve::{Expected, Surface};
use litellm_redis_store::{Remote, RouterTiers};
use litellm_redis_types::Resolution;
use litellm_secrets::SecretResolver;
use parking_lot::Mutex;
use serde::Deserialize;

use crate::{Error, Resources, services::RedisCalls};

const ENVIRONMENT_PING_TIMEOUT: Duration = Duration::from_secs(2);
/// `BaseCache`'s `default_ttl`, which `RedisCache` keeps while `litellm.default_redis_ttl` is unset.
const ROUTER_REDIS_DEFAULT_TTL: Duration = Duration::from_secs(60);
/// The `max_size_per_item` of `InMemoryCache.for_responses`.
const DEFAULT_MAX_ANSWER_KB: usize = 1024;
type Params = Resolution;
/// The name `_is_call_type_supported_by_cache` reads for a `/v1/messages` call: the `@client`
/// function the proxy's router calls.
const MESSAGES_CALL_TYPE: &str = "anthropic_messages";
/// What the native cache's keys start with, under the Redis client's namespace.
const RESPONSE_CACHE_PREFIX: &str = "litellm";

#[derive(Clone, Default)]
pub struct RedisClients {
    pub coordination: Option<RedisClient>,
    pub transaction_buffer: Option<RedisClient>,
    pub response_cache: Option<RedisClient>,
    /// The Redis `router_settings` names, else the coordination Redis, which the proxy attaches to
    /// a router that names none.
    pub router: Option<RedisClient>,
    pub response_memory: Arc<ResponseMemory>,
}

/// The answers a `type: local` response cache holds, kept while the configs a process serves give
/// them the same expiry, as the proxy keeps its cache when a reload only changes its models. An
/// answer whose JSON is longer than `max_answer_bytes` is not held.
pub struct ResponseMemory {
    max_answer_bytes: usize,
    held: Mutex<Option<(Duration, Arc<InMemoryCache<CacheEntry>>)>>,
}

impl Default for ResponseMemory {
    fn default() -> Self {
        Self::holding(DEFAULT_MAX_ANSWER_KB)
    }
}

impl ResponseMemory {
    fn holding(max_answer_kb: usize) -> Self {
        Self {
            max_answer_bytes: max_answer_kb.saturating_mul(1024),
            held: Mutex::default(),
        }
    }

    fn configured(environment: &dyn Lookup) -> Self {
        Self::holding(
            environment
                .get("MAX_SIZE_PER_ITEM_IN_MEMORY_CACHE_IN_KB")
                .and_then(|kb| kb.trim().parse().ok())
                .unwrap_or(DEFAULT_MAX_ANSWER_KB),
        )
    }

    fn expiring_after(&self, ttl: Duration) -> Arc<InMemoryCache<CacheEntry>> {
        let mut held = self.held.lock();
        match &*held {
            Some((held_ttl, cache)) if *held_ttl == ttl => cache.clone(),
            _ => {
                let cache = Arc::new(InMemoryCache::with_clock_and_size_measurement(
                    None,
                    Some(ttl),
                    Some(self.max_answer_bytes),
                    Some(Arc::new(|entry: &CacheEntry| {
                        Ok(entry.response.to_string().len())
                    })),
                    || {
                        SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                    },
                ));
                *held = Some((ttl, cache.clone()));
                cache
            }
        }
    }
}

#[derive(Debug, PartialEq)]
pub(crate) struct Plan {
    router: Option<Params>,
    coordination: Option<Target>,
    transaction_buffer_fallback: Option<Params>,
    response_cache: Option<Params>,
}

#[derive(Debug, PartialEq)]
enum Target {
    Configured(Params),
    Environment(Params),
}

pub(crate) async fn plan(config: &Config, secrets: &SecretResolver) -> Result<Plan, Error> {
    let router = resolve(Surface::Router(&config.router_settings.redis), secrets).await?;
    let response_cache = match redis_cache_params(config) {
        Some(settings) => resolve(Surface::CacheParams(&settings), secrets).await?,
        None => None,
    };
    let coordination = match &config.general_settings.coordination_redis {
        Some(settings) => resolve(Surface::Coordination(settings), secrets)
            .await?
            .map(Target::Configured),
        None => match (&response_cache, config.litellm_settings.cache == Some(true)) {
            (Some(cache), _) => Some(Target::Configured(cache.clone())),
            (None, true) => resolve(Surface::Environment, secrets)
                .await?
                .map(Target::Configured),
            (None, false) => optional_environment(secrets).await.map(Target::Environment),
        },
    };
    let transaction_buffer_fallback = match (
        &coordination,
        config.general_settings.use_redis_transaction_buffer == Some(true),
    ) {
        (Some(Target::Configured(_)), _) | (_, false) => None,
        (Some(Target::Environment(_)) | None, true) => {
            resolve(Surface::Environment, secrets).await?
        }
    };
    Ok(Plan {
        router,
        coordination,
        transaction_buffer_fallback,
        response_cache,
    })
}

/// The Redis clients `config` names, whose calls are recorded in `services` when it is set.
pub(crate) async fn connect(
    config: &Config,
    resources: &Resources,
    services: Option<Arc<Services>>,
) -> Result<RedisClients, Error> {
    let plan = plan(config, &resources.secrets).await?;
    let environment: &dyn Lookup = resources.environment.as_ref();
    if asks_for_password_refresh(config, environment) {
        tracing::warn!(
            "password_refresh is on, but the Rust gateway's Redis clients read the Redis password once at startup, so a rotated password needs a restart while LITELLM_RUST_FIRST is on"
        );
    }
    let breaker = breaker_config(environment)?;
    let hosts = RedisHosts::default();
    let calls = Arc::new(RedisCalls {
        logged: Arc::new(TracingEvents::new(environment)),
        services,
        breakers: hosts.breaker_registry(),
        runtime: tokio::runtime::Handle::current(),
    });
    let events: Arc<dyn RedisEvents> = calls.clone();
    let http = resources
        .core
        .pool
        .client(&resources.http, ClientVariant::Provider)?;
    let client = |params: Params| -> Result<RedisClient, Error> {
        Ok(hosts.client(
            params,
            HostServices {
                events: Some(events.clone()),
                http: http.clone(),
                environment: resources.environment.clone(),
                credential_provider: None,
            },
            breaker,
        )?)
    };
    let coordination = match plan.coordination {
        Some(Target::Configured(params)) => Some(client(params)?),
        Some(Target::Environment(params)) => match client(params) {
            Ok(client) => reachable(client).await,
            Err(_) => {
                tracing::warn!(
                    "REDIS_* environment variables did not form a valid Redis client, cross-pod coordination stays in memory"
                );
                None
            }
        },
        None => None,
    };
    let transaction_buffer = match (&coordination, plan.transaction_buffer_fallback) {
        (Some(coordination), _) => Some(coordination.clone()),
        (None, Some(params)) => Some(client(params)?),
        (None, None) => None,
    };
    let response_cache = plan.response_cache.map(client).transpose()?;
    let router = match plan.router {
        Some(params) => Some(client(params)?),
        None => coordination.clone(),
    };
    calls.record_breaker_phases();
    Ok(RedisClients {
        coordination,
        transaction_buffer,
        response_cache,
        router,
        response_memory: Arc::new(ResponseMemory::configured(environment)),
    })
}

/// The intervals a Python process reads the routing state at: its defaults unless
/// `DEFAULT_COOLDOWN_REDIS_READ_INTERVAL_SECONDS` or `DEFAULT_MAX_REDIS_BATCH_CACHE_SIZE` says
/// otherwise.
fn router_tiers(environment: &Environment) -> RouterTiers {
    let defaults = RouterTiers::default();
    RouterTiers {
        cooldown_refresh: environment
            .default_cooldown_redis_read_interval_seconds
            .and_then(|interval| seconds(interval).ok())
            .unwrap_or(defaults.cooldown_refresh),
        tracked_reads: environment
            .default_max_redis_batch_cache_size
            .and_then(|size| usize::try_from(size).ok())
            .unwrap_or(defaults.tracked_reads),
        ..defaults
    }
}

/// The routing state on the router's Redis, in memory alone when there is none.
pub(crate) fn routing(redis: &RedisClients, environment: &Environment) -> RoutingCache {
    let remote = redis.router.clone().map(|client| Remote {
        client,
        default_ttl: ROUTER_REDIS_DEFAULT_TTL,
    });
    RoutingCache::new(remote, router_tiers(environment))
}

/// The response cache `/v1/messages` is served from: the `cache_params` Redis, or for a
/// `type: local` cache this process's [`ResponseMemory`], while its settings cache Messages calls without the caller opting in, as `litellm.Cache` would.
pub(crate) fn response_caching(config: &Config, redis: &RedisClients) -> Option<ResponseCaching> {
    let backend = config.litellm_settings.response_cache()?;
    let settings = match &*backend {
        CacheSettings::Redis(settings) => settings.response_cache(),
        CacheSettings::Local(settings) => settings.response_cache(),
        CacheSettings::Other(_) => return None,
    }
    .ok()
    .filter(|settings| {
        settings.mode == CacheMode::DefaultOn && settings.caches(MESSAGES_CALL_TYPE)
    })?;
    let keys = ResponseCacheConfig {
        namespace: RESPONSE_CACHE_PREFIX.to_owned(),
        max_entry_bytes: usize::MAX,
    };
    let service: Arc<dyn ResponseCacheService> = match &*backend {
        CacheSettings::Local(_) => Arc::new(
            ResponseCache::new(redis.response_memory.expiring_after(settings.ttl))
                .with_config(keys),
        ),
        CacheSettings::Redis(_) | CacheSettings::Other(_) => Arc::new(
            ResponseCache::new(Arc::new(RedisCache::new(
                redis.response_cache.clone()?,
                ResponseCacheCodec,
                settings.ttl,
            )))
            .with_config(keys),
        ),
    };
    Some(ResponseCaching {
        service,
        max_messages: settings.max_messages,
    })
}

/// `password_refresh_enabled` in `litellm/_redis.py` for one `password_refresh` value: an `os.environ/` reference is
/// read first, then `_coerces_to_true` decides.
fn setting_asks(value: Option<litellm_python_compat::Value>, environment: &dyn Lookup) -> bool {
    match value {
        Some(litellm_python_compat::Value::Str(text)) => match text.strip_prefix("os.environ/") {
            Some(name) => environment
                .get(name)
                .is_some_and(|value| redis_str_to_bool(&value)),
            None => redis_str_to_bool(&text),
        },
        Some(other) => coerces_to_true(&other),
        None => false,
    }
}

/// Whether the config or the environment turns on `password_refresh`, which the Python proxy reads to re-read a
/// rotated Redis password and the gateway's own Redis clients do not support.
fn asks_for_password_refresh(config: &Config, environment: &dyn Lookup) -> bool {
    let block_asks = |settings: Option<&RedisSettings>| {
        setting_asks(
            settings
                .and_then(|settings| settings.fields().get("password_refresh"))
                .and_then(|value| litellm_python_compat::Value::deserialize(value).ok()),
            environment,
        )
    };
    let router_asks = setting_asks(
        config
            .router_settings
            .redis
            .cache_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.get("password_refresh"))
            .and_then(|value| litellm_python_compat::Value::deserialize(value).ok()),
        environment,
    );
    block_asks(redis_cache_params(config).as_ref())
        || block_asks(config.general_settings.coordination_redis.as_ref())
        || router_asks
        || environment
            .get("REDIS_PASSWORD_REFRESH")
            .is_some_and(|text| redis_str_to_bool(&text))
}

fn redis_cache_params(config: &Config) -> Option<RedisSettings> {
    match config.litellm_settings.response_cache()?.into_owned() {
        CacheSettings::Redis(redis) => Some(*redis),
        CacheSettings::Local(_) | CacheSettings::Other(_) => None,
    }
}

async fn resolve(surface: Surface<'_>, secrets: &SecretResolver) -> Result<Option<Params>, Error> {
    let resolution = litellm_redis_resolve::resolve(surface, secrets).await?;
    for ignored in resolution.iter().flat_map(|resolution| &resolution.ignored) {
        tracing::warn!(
            "Redis setting {} is not supported by the Rust client and is ignored: {}",
            ignored.setting,
            ignored.consequence
        );
    }
    Ok(resolution)
}

async fn optional_environment(secrets: &SecretResolver) -> Option<Params> {
    match resolve(Surface::Environment, secrets).await {
        Ok(params) => params,
        Err(error) => {
            tracing::warn!(error = %error, "REDIS_* environment variables are invalid, cross-pod coordination stays in memory");
            None
        }
    }
}

async fn reachable(client: RedisClient) -> Option<RedisClient> {
    match tokio::time::timeout(ENVIRONMENT_PING_TIMEOUT, client.ping()).await {
        Ok(Ok(())) => Some(client),
        Ok(Err(error)) => {
            tracing::warn!(%error, "REDIS_* environment variables named a Redis that is not reachable, cross-pod coordination stays in memory");
            None
        }
        Err(_) => {
            tracing::warn!(
                "REDIS_* environment variables named a Redis that did not answer PING in 2s, cross-pod coordination stays in memory"
            );
            None
        }
    }
}

fn parse_seconds(text: &str) -> Option<Duration> {
    text.parse::<f64>()
        .ok()
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
}

fn breaker_config(lookup: &dyn Lookup) -> Result<Option<BreakerConfig>, Error> {
    let enabled = lookup
        .get("REDIS_CIRCUIT_BREAKER_ENABLED")
        .is_none_or(|value| lower_is_true(&value));
    if !enabled {
        return Ok(None);
    }
    let defaults = BreakerConfig::default();
    Ok(Some(BreakerConfig {
        failure_threshold: environment_value(
            lookup,
            "REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD",
            Expected::Integer,
            |text| text.parse().ok(),
        )?
        .unwrap_or(defaults.failure_threshold),
        recovery_timeout: environment_value(
            lookup,
            "REDIS_CIRCUIT_BREAKER_RECOVERY_TIMEOUT",
            Expected::Seconds,
            parse_seconds,
        )?
        .unwrap_or(defaults.recovery_timeout),
        timeout_min_duration: environment_value(
            lookup,
            "REDIS_CIRCUIT_BREAKER_TIMEOUT_MIN_DURATION",
            Expected::Seconds,
            parse_seconds,
        )?
        .unwrap_or(defaults.timeout_min_duration),
    }))
}

fn environment_value<T>(
    lookup: &dyn Lookup,
    name: &str,
    expected: Expected,
    parse: impl Fn(&str) -> Option<T>,
) -> Result<Option<T>, litellm_redis_resolve::Error> {
    lookup
        .get(name)
        .map(|value| {
            parse(&value).ok_or_else(|| litellm_redis_resolve::Error::Invalid {
                setting: name.to_owned(),
                expected,
            })
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc, time::Duration};

    use litellm_cache_memory::Expiry;
    use litellm_cache_response::CacheEntry;
    use litellm_config::{Config, Environment};
    use litellm_redis_client::{Namespace, Standalone, StaticAuth, commands};
    use litellm_redis_store::{RouterTiers, cache_invalidation, config_sync};
    use litellm_redis_testing::RedisServer;
    use litellm_redis_types::{Auth, HealthCheck};
    use litellm_router_core::{RouterCache, health::CooldownValue};
    use rstest::rstest;

    use super::{Params, Plan, ResponseMemory, Target, asks_for_password_refresh, plan};
    use crate::{Error, Resources};

    fn resources(config: &Config, environment: &[(&str, &str)]) -> Resources {
        let environment: HashMap<String, String> = environment
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect();
        Resources::over(
            config,
            Arc::new(move |name: &str| environment.get(name).cloned()),
        )
        .unwrap()
    }

    async fn connect(
        config: &Config,
        environment: &[(&str, &str)],
    ) -> Result<super::RedisClients, Error> {
        super::connect(config, &resources(config, environment), None).await
    }

    fn standalone(name: &str, port: u16, db: i64) -> litellm_redis_client::Target {
        litellm_redis_client::Target::Standalone(Standalone {
            host: name.to_owned(),
            port,
            tls: None,
            db,
        })
    }

    fn host(name: &str, port: u16) -> Params {
        Params {
            target: standalone(name, port, 0),
            auth: Auth::Static(StaticAuth::default()),
            namespace: None,
            timeout: None,
            connect_timeout: None,
            health_check: HealthCheck::Unset,
            keepalive: true,
            ignored: Vec::new(),
        }
    }

    #[rstest]
    #[case::cache_params(
        "litellm_settings:\n  cache: true\n  cache_params:\n    type: redis\n    host: redis\n    password_refresh: true",
        &[],
        true
    )]
    #[case::coordination_redis(
        "general_settings:\n  coordination_redis:\n    host: redis\n    password_refresh: \"True\"",
        &[],
        true
    )]
    #[case::router_cache_kwargs(
        "router_settings:\n  redis_host: redis\n  redis_port: 6379\n  cache_kwargs:\n    password_refresh: true",
        &[],
        true
    )]
    #[case::environment("model_list: []", &[("REDIS_PASSWORD_REFRESH", "yes")], true)]
    #[case::reference(
        "general_settings:\n  coordination_redis:\n    host: redis\n    password_refresh: os.environ/REFRESH_FLAG",
        &[("REFRESH_FLAG", "true")],
        true
    )]
    #[case::number(
        "litellm_settings:\n  cache: true\n  cache_params:\n    type: redis\n    host: redis\n    password_refresh: 1",
        &[],
        true
    )]
    #[case::off(
        "general_settings:\n  coordination_redis:\n    host: redis\n    password_refresh: false",
        &[("REDIS_PASSWORD_REFRESH", "false")],
        false
    )]
    fn password_refresh_is_noticed_wherever_the_python_proxy_reads_it(
        #[case] yaml: &str,
        #[case] environment: &[(&str, &str)],
        #[case] expected: bool,
    ) {
        let config = Config::from_yaml(yaml).unwrap();
        let resources = resources(&config, environment);

        assert_eq!(
            asks_for_password_refresh(&config, resources.environment.as_ref()),
            expected
        );
    }

    async fn resolved(yaml: &str, environment: &[(&str, &str)]) -> Result<Plan, Error> {
        let config = Config::from_yaml(yaml).unwrap();
        plan(&config, &resources(&config, environment).secrets).await
    }

    fn configured(coordination: Params, response_cache: Option<Params>) -> Plan {
        Plan {
            coordination: Some(Target::Configured(coordination)),
            response_cache,
            ..NO_REDIS
        }
    }

    const NO_REDIS: Plan = Plan {
        router: None,
        coordination: None,
        transaction_buffer_fallback: None,
        response_cache: None,
    };

    #[rstest]
    #[case::nothing_configured("model_list: []", &[], NO_REDIS)]
    #[case::coordination_block_wins_over_the_cache_redis(
        "general_settings:\n  coordination_redis:\n    host: coord\nlitellm_settings:\n  cache: true\n  cache_params:\n    type: redis\n    host: cache",
        &[],
        configured(host("coord", 6379), Some(host("cache", 6379)))
    )]
    #[case::cache_params_without_cache_true_are_unused(
        "litellm_settings:\n  cache_params:\n    type: redis\n    host: cache",
        &[],
        NO_REDIS
    )]
    #[case::non_redis_cache_takes_coordination_from_the_environment_without_a_ping(
        "litellm_settings:\n  cache: true\n  cache_params:\n    type: local",
        &[("REDIS_HOST", "env")],
        configured(host("env", 6379), None)
    )]
    #[case::a_cache_with_no_params_is_the_environments_redis(
        "litellm_settings:\n  cache: true",
        &[("REDIS_HOST", "env")],
        configured(host("env", 6379), Some(host("env", 6379)))
    )]
    #[case::environment_only_coordination_is_probed(
        "model_list: []",
        &[("REDIS_HOST", "env")],
        Plan { coordination: Some(Target::Environment(host("env", 6379))), ..NO_REDIS }
    )]
    #[case::the_transaction_buffer_falls_back_to_the_environment_only_when_enabled(
        "general_settings:\n  use_redis_transaction_buffer: \"true\"",
        &[("REDIS_HOST", "env")],
        Plan { coordination: Some(Target::Environment(host("env", 6379))), transaction_buffer_fallback: Some(host("env", 6379)), ..NO_REDIS }
    )]
    #[case::router_settings_name_the_routers_own_redis(
        "router_settings:\n  redis_host: router\n  redis_port: 6380\n  redis_db: 2\n  cache_kwargs:\n    port: 6381",
        &[("REDIS_HOST", "env")],
        Plan { router: Some(Params { target: standalone("router", 6381, 2), ..host("router", 6381) }), coordination: Some(Target::Environment(host("env", 6379))), ..NO_REDIS }
    )]
    #[tokio::test]
    async fn resolves_each_redis_role_like_the_proxy(
        #[case] yaml: &str,
        #[case] environment: &[(&str, &str)],
        #[case] expected: Plan,
    ) {
        assert_eq!(resolved(yaml, environment).await.unwrap(), expected);
    }

    #[rstest]
    #[case::omitted("", None)]
    #[case::null("namespace: null", None)]
    #[case::empty("namespace: ''", Some(""))]
    #[case::named("namespace: app", Some("app"))]
    #[tokio::test]
    async fn coordination_channels_match_the_proxy(
        #[case] setting: &str,
        #[case] proxy: Option<&str>,
    ) {
        let yaml =
            format!("general_settings:\n  coordination_redis:\n    host: redis\n    {setting}");
        let Some(Target::Configured(params)) = resolved(&yaml, &[]).await.unwrap().coordination
        else {
            panic!("expected configured coordination Redis");
        };
        let namespace = params.namespace.map(Namespace::new).unwrap_or_default();
        assert_eq!(
            cache_invalidation::channel(namespace.as_str()),
            cache_invalidation::channel(proxy)
        );
        assert_eq!(
            config_sync::channel(namespace.as_str()),
            config_sync::channel(proxy)
        );
    }

    #[rstest]
    #[case::the_same_ttl(60, true)]
    #[case::another_ttl(30, false)]
    fn a_local_cache_outlives_a_reload_that_keeps_its_ttl(#[case] ttl: u64, #[case] kept: bool) {
        let memory = ResponseMemory::default();
        let entry = CacheEntry {
            timestamp: None,
            response: "an answer".into(),
        };
        memory
            .expiring_after(Duration::from_secs(60))
            .set_cache("key", entry.clone(), Expiry::KeepExisting(None))
            .unwrap();

        let answered = memory
            .expiring_after(Duration::from_secs(ttl))
            .get_cache("key")
            .unwrap();

        assert_eq!(answered, kept.then_some(entry));
    }

    #[rstest]
    #[case::at_the_default(None, 1024 * 1024 - 2, true)]
    #[case::over_the_default(None, 1024 * 1024 - 1, false)]
    #[case::at_a_set_limit(Some("2"), 2 * 1024 - 2, true)]
    #[case::over_a_set_limit(Some("2"), 2 * 1024 - 1, false)]
    #[case::a_limit_that_is_no_number(Some("big"), 1024 * 1024 - 1, false)]
    fn a_local_cache_holds_no_answer_over_its_limit(
        #[case] limit_kb: Option<&'static str>,
        #[case] letters: usize,
        #[case] held: bool,
    ) {
        let cache = ResponseMemory::configured(&move |name: &str| {
            (name == "MAX_SIZE_PER_ITEM_IN_MEMORY_CACHE_IN_KB")
                .then_some(limit_kb)
                .flatten()
                .map(str::to_owned)
        })
        .expiring_after(Duration::from_secs(60));
        let entry = CacheEntry {
            timestamp: None,
            response: "a".repeat(letters).into(),
        };
        cache
            .set_cache("key", entry, Expiry::KeepExisting(None))
            .unwrap();
        assert_eq!(cache.get_cache("key").unwrap().is_some(), held);
    }

    #[rstest]
    #[tokio::test]
    async fn redis_migration_regression_preserves_borrowed_cache_namespace() {
        let yaml = "litellm_settings:\n  cache: true\n  cache_params:\n    type: redis\n    host: cache\n    namespace: responses\n    ttl: 600";
        let cache = Params {
            namespace: Some("responses".to_owned()),
            ..host("cache", 6379)
        };

        assert_eq!(
            resolved(yaml, &[]).await.unwrap(),
            configured(cache.clone(), Some(cache))
        );
    }

    #[rstest]
    #[tokio::test]
    async fn borrowed_coordination_and_transaction_buffer_share_the_cache_namespace() {
        let server = RedisServer::start().await.unwrap();
        let config = Config::from_yaml(&format!(
            "litellm_settings:\n  cache: true\n  cache_params:\n    type: redis\n    host: 127.0.0.1\n    port: {}\n    namespace: responses",
            port_of(&server)
        ))
        .unwrap();
        let clients = connect(&config, &[]).await.unwrap();
        let coordination = clients.coordination.unwrap();
        let buffer = clients.transaction_buffer.unwrap();
        let cache = clients.response_cache.unwrap();
        let unnamespaced = connect(&coordination_config(&server), &[])
            .await
            .unwrap()
            .coordination
            .unwrap();

        coordination
            .send(commands::set("rate-limit", "1", Duration::from_secs(60)))
            .await
            .unwrap();
        buffer
            .send(commands::set("spend", "2", Duration::from_secs(60)))
            .await
            .unwrap();

        assert_eq!(
            cache
                .send(commands::get::<String>("rate-limit"))
                .await
                .unwrap()
                .as_deref(),
            Some("1")
        );
        assert_eq!(
            cache
                .send(commands::get::<String>("spend"))
                .await
                .unwrap()
                .as_deref(),
            Some("2")
        );
        assert_eq!(
            unnamespaced
                .send(commands::get::<String>("responses:rate-limit"))
                .await
                .unwrap()
                .as_deref(),
            Some("1")
        );
        assert_eq!(
            unnamespaced
                .send(commands::get::<String>("responses:spend"))
                .await
                .unwrap()
                .as_deref(),
            Some("2")
        );
        assert!(
            unnamespaced
                .send(commands::get::<String>("rate-limit"))
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            unnamespaced
                .send(commands::get::<String>("spend"))
                .await
                .unwrap()
                .is_none()
        );
    }

    #[rstest]
    #[case::malformed_cluster_nodes(&[("REDIS_CLUSTER_NODES", "[{\"host\": ")])]
    #[tokio::test]
    async fn redis_migration_regression_malformed_optional_environment_is_absent(
        #[case] environment: &[(&str, &str)],
    ) {
        assert_eq!(
            resolved("model_list: []", environment).await.unwrap(),
            NO_REDIS
        );
    }

    #[rstest]
    #[case::optional_environment("model_list: []", &[("REDIS_HOST", "env"), ("REDIS_PORT", "not-a-port")])]
    #[case::transaction_buffer_environment(
        "general_settings:\n  use_redis_transaction_buffer: true",
        &[("REDIS_HOST", "env"), ("REDIS_PORT", "not-a-port")]
    )]
    #[case::response_cache(
        "litellm_settings:\n  cache: true\n  cache_params:\n    type: redis\n    host: env\n    port: not-a-port",
        &[]
    )]
    #[tokio::test]
    async fn a_malformed_port_outside_the_coordination_block_falls_back_to_6379_like_redis_py(
        #[case] yaml: &str,
        #[case] environment: &[(&str, &str)],
    ) {
        let plan = resolved(yaml, environment).await.unwrap();

        let target = match (plan.coordination, plan.transaction_buffer_fallback) {
            (Some(Target::Configured(params) | Target::Environment(params)), _)
            | (None, Some(params)) => params,
            (None, None) => panic!("expected a Redis target"),
        };
        assert_eq!(target.target, host("env", 6379).target);
    }

    #[rstest]
    #[case::port("port: not-a-port", "port")]
    #[case::ssl("ssl: maybe", "ssl")]
    #[tokio::test]
    async fn a_malformed_coordination_block_fails_like_the_pydantic_model(
        #[case] setting: &str,
        #[case] expected: &str,
    ) {
        let error = resolved(
            &format!("general_settings:\n  coordination_redis:\n    host: coord\n    {setting}"),
            &[],
        )
        .await
        .unwrap_err();

        assert!(
            matches!(error, Error::Redis(litellm_redis_resolve::Error::Invalid { setting, .. }) if setting == expected)
        );
    }

    #[rstest]
    #[tokio::test]
    async fn redis_migration_regression_invalid_optional_environment_url_is_absent() {
        let config = Config::from_yaml("model_list: []").unwrap();

        let clients = connect(&config, &[("REDIS_URL", "not a redis URL")])
            .await
            .unwrap();

        assert!(clients.coordination.is_none());
    }

    fn port_of(server: &RedisServer) -> String {
        server.url().rsplit(':').next().unwrap().to_owned()
    }

    #[rstest]
    #[case::unset(None, None, RouterTiers::default())]
    #[case::set(
        Some(2.5),
        Some(42),
        RouterTiers { cooldown_refresh: Duration::from_millis(2500), tracked_reads: 42, ..RouterTiers::default() }
    )]
    #[case::an_interval_that_is_not_a_time_keeps_the_default(
        Some(f64::NAN),
        None,
        RouterTiers::default()
    )]
    fn the_routing_state_is_read_at_the_intervals_the_environment_sets(
        #[case] interval: Option<f64>,
        #[case] size: Option<u64>,
        #[case] tiers: RouterTiers,
    ) {
        let environment = Environment {
            default_cooldown_redis_read_interval_seconds: interval,
            default_max_redis_batch_cache_size: size,
            ..Environment::default()
        };

        assert_eq!(super::router_tiers(&environment), tiers);
    }

    #[rstest]
    #[case::the_coordination_redis_when_router_settings_name_none(false)]
    #[case::the_redis_router_settings_name(true)]
    #[tokio::test]
    async fn routing_state_is_shared_through(#[case] named: bool) {
        let coordination = RedisServer::start().await.unwrap();
        let own = RedisServer::start().await.unwrap();
        let router_settings = match named {
            true => format!(
                "\nrouter_settings:\n  redis_host: 127.0.0.1\n  redis_port: {}",
                port_of(&own)
            ),
            false => String::new(),
        };
        let config = Config::from_yaml(&format!(
            "general_settings:\n  coordination_redis:\n    host: 127.0.0.1\n    port: {}{router_settings}",
            port_of(&coordination)
        ))
        .unwrap();
        let resources = resources(&config, &[]);
        let clients = super::connect(&config, &resources, None).await.unwrap();
        let routing = super::routing(&clients, &Environment::default());

        routing
            .put_cooldown(
                "dep-a",
                &CooldownValue {
                    exception_received: "RateLimitError".to_owned(),
                    status_code: "429".to_owned(),
                    timestamp: 1_730_000_000.0,
                    cooldown_time: 30.0,
                },
                Duration::from_secs(30),
            )
            .await
            .unwrap();

        let held = |server: &RedisServer| {
            let config = coordination_config(server);
            async move {
                connect(&config, &[])
                    .await
                    .unwrap()
                    .coordination
                    .unwrap()
                    .send(commands::get::<String>("deployment:dep-a:cooldown"))
                    .await
                    .unwrap()
                    .is_some()
            }
        };
        assert_eq!(
            (held(&coordination).await, held(&own).await),
            (!named, named)
        );
    }

    fn coordination_config(server: &RedisServer) -> Config {
        Config::from_yaml(&format!(
            "general_settings:\n  coordination_redis:\n    host: 127.0.0.1\n    port: {}\n    socket_timeout: 0.5",
            port_of(server)
        ))
        .unwrap()
    }

    async fn eventually_pings(client: &litellm_redis_client::RedisClient) -> bool {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        while tokio::time::Instant::now() < deadline {
            if client.ping().await.is_ok() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        false
    }

    #[rstest]
    #[tokio::test]
    async fn boot_does_not_wait_for_a_configured_redis_that_is_down() {
        let server = RedisServer::start().await.unwrap();
        server.stop().await.unwrap();

        let clients = connect(&coordination_config(&server), &[]).await.unwrap();
        let coordination = clients.coordination.unwrap();
        let while_down = coordination.ping().await;
        server.resume().await.unwrap();

        assert!(while_down.is_err());
        assert!(eventually_pings(&coordination).await);
    }

    #[rstest]
    #[tokio::test]
    async fn the_coordination_client_survives_a_redis_restart_and_backs_the_transaction_buffer() {
        let server = RedisServer::start().await.unwrap();
        let clients = connect(&coordination_config(&server), &[]).await.unwrap();
        let coordination = clients.coordination.unwrap();
        coordination
            .send(commands::set("written", "1", Duration::from_secs(60)))
            .await
            .unwrap();

        server.restart().await.unwrap();

        assert!(eventually_pings(&coordination).await);
        let buffer = clients.transaction_buffer.unwrap();
        assert!(buffer.ping().await.is_ok());
    }

    #[rstest]
    #[tokio::test]
    async fn an_environment_only_tls_redis_is_reached_with_its_ca() {
        crate::install_crypto_provider();
        let server = litellm_redis_testing::RedisTlsServer::start(false)
            .await
            .unwrap();
        let ca = server.files().ca.display().to_string();
        let port = server.port().to_string();
        let config = Config::from_yaml("model_list: []").unwrap();

        let clients = connect(
            &config,
            &[
                ("REDIS_HOST", server.host()),
                ("REDIS_PORT", port.as_str()),
                ("REDIS_SSL", "true"),
                ("REDIS_SSL_CA_CERTS", ca.as_str()),
            ],
        )
        .await
        .unwrap();

        assert!(clients.coordination.is_some());
    }

    #[rstest]
    #[tokio::test]
    async fn an_unreachable_environment_only_redis_leaves_coordination_in_memory() {
        let server = RedisServer::start().await.unwrap();
        let port = port_of(&server);
        server.stop().await.unwrap();
        let config = Config::from_yaml("model_list: []").unwrap();

        let clients = connect(
            &config,
            &[("REDIS_HOST", "127.0.0.1"), ("REDIS_PORT", port.as_str())],
        )
        .await
        .unwrap();

        assert!(clients.coordination.is_none());
        assert!(clients.transaction_buffer.is_none());
    }

    #[rstest]
    #[tokio::test]
    async fn a_reachable_environment_only_redis_becomes_coordination() {
        let server = RedisServer::start().await.unwrap();
        let port = port_of(&server);
        let config = Config::from_yaml("model_list: []").unwrap();

        let clients = connect(
            &config,
            &[("REDIS_HOST", "127.0.0.1"), ("REDIS_PORT", port.as_str())],
        )
        .await
        .unwrap();

        assert!(clients.coordination.unwrap().ping().await.is_ok());
    }
}
