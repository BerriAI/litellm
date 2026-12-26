use std::{num::NonZeroUsize, sync::Arc, time::Duration};

use axum::extract::FromRef;
use futures_util::StreamExt;
use litellm_callbacks_prometheus::services::Services;
use litellm_config::{Config, Environment, GeneralSettings};
use litellm_db::Pools;
use litellm_env::{Lookup, ProcessEnvironment};
use litellm_gateway_auth::Auth;
use litellm_license::Entitlements;
use litellm_redis_client::RedisClient;
use litellm_redis_store::{
    Clock, Remote,
    auth_cache::{AuthCache, Settings},
    cache_invalidation::{self, CacheInvalidation},
    rate_limits::RateLimits,
    spend_counters::SpendCounters,
    system_clock,
    transaction_buffer::TransactionBuffer,
};
use litellm_repositories::{Database, GatewayRequestRepository};
use tokio::runtime::Handle;

use crate::{
    Error, FlushSupervisor, Gateway, Inference, KeyLimiter, McpServers, Metrics, RedisClients,
    Resources, SpendLog,
    callbacks::parallel_request_limiter,
    db,
    gateway_requests::GatewayRequests,
    host::{
        self, RustRows,
        auth::{AuthStore, JwtIo},
    },
    license::build_license,
    periodic::{self, PeriodicJob},
};

/// How long shutdown gives the calls still logging and the batching callbacks, together.
const CALLBACK_DRAIN_DEADLINE: Duration = Duration::from_secs(30);

/// How long of that shutdown lets a stream whose client left be read on. What is left is for the
/// logs of the calls whose stream is then closed.
const READ_ON_AT_SHUTDOWN: Duration = Duration::from_secs(20);

#[derive(Clone)]
pub struct AppState {
    pub inference: Arc<Gateway>,
    pub redis: RedisClients,
    pub database: Option<Pools>,
    /// True when the config names a database the gateway cannot sign in to (token auth), so the
    /// proxy holds rows the gateway cannot read.
    pub database_unread: bool,
    /// Where a virtual key is read from: the auth cache in front of the proxy's database. `None`
    /// without a database.
    pub auth_store: Option<Arc<AuthStore>>,
    /// HTTP client and document cache for Rust JWT verification (JWKS, OIDC discovery).
    pub jwt_io: Arc<JwtIo>,
    pub entitlements: Arc<Entitlements>,
    /// The proxy's `parallel_request_limiter_v3`, which the inference routes' callback stage runs
    /// and the limit check before the body asks.
    pub key_limiter: Arc<KeyLimiter>,
    /// The spend log callback the inference routes' callback stage runs, and the writer it queues
    /// to, `None` without a database.
    pub spend_logs: Option<Arc<SpendLog>>,
    /// The config's `environment_variables` in front of the process environment.
    pub environment: Arc<dyn Lookup + Send + Sync>,
    /// What the key limits and model group capacity count in, in this process's memory when there
    /// is no coordination Redis.
    pub counters: Arc<RateLimits>,
    /// The variables only the environment holds, read through `environment`, for the readers
    /// Python runs after its config exported them, such as the key limiter and admit.
    pub variables: Environment,
    /// The gateway request counts the request volume middleware records. `None` without a
    /// database.
    pub gateway_requests: Option<Arc<GatewayRequests>>,
    /// The Prometheus logger's metrics, kept for the life of the process so a reload keeps every
    /// series.
    pub metrics: Arc<Metrics>,
    /// Where `prometheus_system` records the calls to services, when the config read at boot
    /// names it. A reload keeps it, as it keeps the clients and pools that report to it.
    pub services: Option<Arc<Services>>,
    /// The job that writes `gateway_requests` every `PROXY_BATCH_WRITE_AT` seconds.
    pub gateway_requests_flush: Option<Arc<PeriodicJob>>,
    /// The last flushes of the callbacks of each config this state's lineage replaced.
    pub flushes: FlushSupervisor,
    /// Whether a stored MCP server forwards a caller's header upstream, read again for the life of
    /// the process.
    pub mcp_servers: McpServers,
}

impl AppState {
    pub async fn build(config: &Config, environment: &Environment) -> Result<Self, Error> {
        Self::over(config, environment, &Resources::build(config)?).await
    }

    /// The state `config` describes, built from the `resources` made for it. `environment` is
    /// the process's alone, for the settings Python reads before it loads its config.
    pub async fn over(
        config: &Config,
        environment: &Environment,
        resources: &Resources,
    ) -> Result<Self, Error> {
        let variables = Environment::read(&*resources.environment)?;
        let metrics = Metrics::new(&*resources.environment, &variables, config)?;
        let services = crate::services::is_prometheus_system(config)
            .then(|| metrics.services().map(Arc::new))
            .transpose()?;
        let redis = crate::redis::connect(config, resources, services.clone()).await?;
        let routing = crate::redis::routing(&redis, environment);
        let counters = parallel_request_limiter::counters(redis.coordination.clone());
        let connected = db::connect(config, &resources.secrets, services.clone()).await?;
        let database_unread = matches!(connected, db::Connected::Unread);
        let connected = connected.pools();
        let auth_cache = Arc::new(auth_cache(config, &redis, system_clock()));
        let batch_write_at = periodic::batch_write_at(&config.general_settings, environment);
        let spend_logs = connected.as_ref().map(|(_, repositories)| {
            Arc::new(SpendLog::start(
                repositories,
                &redis,
                &variables,
                batch_write_at,
                auth_cache.clone(),
                config.general_settings.spend().unwrap_or_default(),
            ))
        });
        let flushes = FlushSupervisor::default();
        let mcp_servers = match &connected {
            Some((_, repositories)) => {
                Box::pin(McpServers::read(
                    repositories.clone(),
                    crate::reload_every(config),
                ))
                .await
            }
            None if database_unread => McpServers::unread(),
            None => McpServers::default(),
        };
        let Inference {
            gateway: inference,
            key_limiter,
        } = crate::inference_over(
            config,
            &variables,
            resources,
            routing,
            &redis,
            counters.clone(),
            spend_logs.as_deref(),
            &flushes,
            Some(&metrics),
            services.clone(),
        )
        .await?;
        let (database, connected) = connected
            .zip(spend_logs.as_ref())
            .map(|((pools, repositories), spend_logs)| {
                let requests = Arc::new(GatewayRequests::new());
                let flush = gateway_requests_flush(
                    requests.clone(),
                    spend_logs.buffered(),
                    GatewayRequestRepository::new(repositories.clone()),
                    batch_write_at,
                );
                let spend_counters = spend_logs.spend_counters().clone();
                let auth_store =
                    Arc::new(auth_store(auth_cache, &redis, repositories, spend_counters));
                (pools, (auth_store, (requests, Arc::new(flush))))
            })
            .unzip();
        let (auth_store, gateway_requests) = connected.unzip();
        let (gateway_requests, gateway_requests_flush) = gateway_requests.unzip();
        let entitlements = Arc::new(build_license(config, environment, resources).await);
        let jwt_client = resources.core.pool.client(
            &host::auth::jwt_client_config(&resources.http),
            litellm_http::ClientVariant::NoRedirect,
        )?;
        let jwt_io = Arc::new(JwtIo::new(jwt_client));
        Ok(Self {
            inference,
            redis,
            database,
            database_unread,
            auth_store,
            jwt_io,
            entitlements,
            key_limiter,
            spend_logs,
            environment: resources.environment.clone(),
            counters,
            variables,
            gateway_requests,
            gateway_requests_flush,
            flushes,
            mcp_servers,
            metrics,
            services,
        })
    }

    /// The state `config` describes, built over what this one keeps for the life of the process:
    /// the Redis clients, the database pools and the keys read through them, the license, the
    /// HTTP client pool, the deployments' routing state and the limiters' counters. Only what
    /// `config` decides is built again, its environment, router and callbacks, and the kept auth
    /// cache takes its `user_api_key_cache_max_size`, as the proxy's reload resizes it. Its TTL
    /// stays the one boot read, as the proxy reads `user_api_key_cache_ttl` only at startup.
    pub async fn next(&self, config: &Config) -> Result<Self, Error> {
        let resources = Resources::sharing(
            config,
            Arc::new(ProcessEnvironment),
            self.inference.resources.clone(),
        )?;
        let variables = Environment::read(&*resources.environment)?;
        let Inference {
            gateway: inference,
            key_limiter,
        } = crate::inference_over(
            config,
            &variables,
            &resources,
            self.inference.shared_routing(),
            &self.redis,
            self.counters.clone(),
            self.spend_logs.as_deref(),
            &self.flushes,
            Some(&self.metrics),
            self.services.clone(),
        )
        .await?;
        if let Some(auth_store) = &self.auth_store {
            auth_store.resize(auth_cache_settings(&config.general_settings).memory_entries);
        }
        inference.install((*self.inference.cost_map()).clone());
        Ok(Self {
            inference,
            key_limiter,
            environment: resources.environment,
            variables,
            ..self.clone()
        })
    }

    /// Who the inference routes and `admit` authenticate, which the core decides over the Rust
    /// host: the master key of `config`, and with a database a virtual key it holds. A key's own
    /// budget is checked only with the spend logs, whose counters the budget checks read.
    pub(crate) fn auth(&self, config: &Config) -> Auth<RustRows> {
        host::auth::auth_over(
            config,
            self.auth_store.clone(),
            self.spend_logs.is_some(),
            Some(self.jwt_io.clone()),
            self.entitlements.is_enterprise(),
            &*self.environment,
            Some(self.inference.router.clone()),
        )
    }

    /// Waits for the calls still logging, closing the streams still read on after their client left
    /// once [`READ_ON_AT_SHUTDOWN`] passed so their calls are charged what was read, and drains the batching callbacks, of this config and of
    /// the ones it replaced, for up to [`CALLBACK_DRAIN_DEADLINE`] in all, drains the spend logs still queued, writes the gateway request counts
    /// still in memory, then closes the database pools.
    pub async fn close(&self) {
        let flushed = self
            .flushes
            .close(tokio::time::Instant::now() + CALLBACK_DRAIN_DEADLINE);
        tokio::pin!(flushed);
        if tokio::time::timeout(READ_ON_AT_SHUTDOWN, &mut flushed)
            .await
            .is_err()
        {
            litellm_host::detached::stop_all();
            flushed.await;
        }
        if let Some(spend_logs) = &self.spend_logs {
            spend_logs.drain().await;
        }
        if let Some(flush) = &self.gateway_requests_flush {
            flush.close().await;
        }
        self.mcp_servers.close().await;
        if let Some(database) = &self.database {
            database.close().await;
        }
    }
}

/// `update_gateway_requests_job`: flushes `requests` every batch write interval and once more on
/// shutdown, through `repository` or to the Redis lists of `buffered`.
fn gateway_requests_flush(
    requests: Arc<GatewayRequests>,
    buffered: Option<TransactionBuffer>,
    repository: GatewayRequestRepository,
    batch_write_at: Duration,
) -> PeriodicJob {
    let repository = Arc::new(repository);
    PeriodicJob::start(periodic::batch_write_interval(batch_write_at), move || {
        let (requests, repository) = (requests.clone(), repository.clone());
        let buffered = buffered.clone();
        async move {
            match buffered {
                Some(buffer) => requests.flush_buffer(&buffer).await,
                None => requests.flush(&repository).await,
            }
        }
    })
}

/// Where the gateway reads a virtual key: through `cache`, the auth cache Python's
/// `UserApiKeyCache` is, which the spend log reads a cached tag's spend from too. Every pod's
/// evictions reach its memory whenever a coordination Redis carries them, as Python subscribes
/// with `enable_redis_auth_cache` on or off, and so do its spend resets, to `spend_counters`, the
/// counters the spend log charges.
pub(crate) fn auth_store(
    cache: Arc<AuthCache>,
    redis: &RedisClients,
    database: Database,
    spend_counters: Arc<SpendCounters>,
) -> AuthStore {
    if let Some(client) = &redis.coordination {
        hear_evictions(&cache, spend_counters, client);
    }
    AuthStore::new(cache, database)
}

/// Drops from this process's memory every key a pod evicts, Python or Rust, for as long as
/// `cache` lives. The store keeps a copy of each key it reads there, and without this a blocked
/// key would keep answering from it until the copy expired. A spend reset's counter and floor
/// reach `spend_counters`, so a spend read never answers the spend from before the reset.
fn hear_evictions(
    cache: &Arc<AuthCache>,
    spend_counters: Arc<SpendCounters>,
    client: &RedisClient,
) {
    let channel = CacheInvalidation::new(
        client.clone(),
        client.namespace().as_str(),
        Handle::current(),
    );
    let mut evictions = channel.subscribe();
    let cache = Arc::downgrade(cache);
    litellm_call_scope::spawn_detached(async move {
        while let Some(invalidation) = evictions.next().await {
            let Some(cache) = cache.upgrade() else {
                return;
            };
            cache_invalidation::apply(&invalidation, &cache, &spend_counters);
        }
    });
}

/// Python's `UserApiKeyCache`, with the coordination Redis attached when
/// `enable_redis_auth_cache` is on, sized as `general_settings` sizes it (see [`auth_cache_settings`]).
/// Every write the gateway makes takes the cache's TTL, so no Redis write takes the client's default.
pub(crate) fn auth_cache(config: &Config, redis: &RedisClients, now: Clock) -> AuthCache {
    const NEVER_TAKEN: Duration = Duration::ZERO;
    let remote = redis
        .coordination
        .clone()
        .filter(|_| config.litellm_settings.enable_redis_auth_cache == Some(true))
        .map(|client| Remote {
            client,
            default_ttl: NEVER_TAKEN,
        });
    AuthCache::with_clock(remote, auth_cache_settings(&config.general_settings), now)
}

/// `UserAPIKeyCacheTTLEnum.in_memory_cache_ttl`, what the proxy keeps an auth object for unless
/// `user_api_key_cache_ttl` says otherwise.
const KEY_TTL: Duration = Duration::from_secs(60);

/// What the proxy's startup makes of `user_api_key_cache` (`load_config` in `proxy_server.py`):
/// `user_api_key_cache_ttl` seconds for every entry, in memory and in Redis, else
/// `UserAPIKeyCacheTTLEnum`'s 60, and `user_api_key_cache_max_size` entries in each partition, else
/// `InMemoryCache`'s 200.
fn auth_cache_settings(settings: &GeneralSettings) -> Settings {
    Settings {
        memory_entries: settings
            .user_api_key_cache_max_size
            .map_or(Settings::default().memory_entries, NonZeroUsize::get),
        memory_ttl: Some(settings.user_api_key_cache_ttl.unwrap_or(KEY_TTL)),
    }
}

impl FromRef<AppState> for RedisClients {
    fn from_ref(state: &AppState) -> Self {
        state.redis.clone()
    }
}

impl FromRef<AppState> for Option<Pools> {
    fn from_ref(state: &AppState) -> Self {
        state.database.clone()
    }
}

#[cfg(test)]
mod tests {
    use futures_util::StreamExt;
    use litellm_gateway_auth_core::Token;
    use litellm_host::{detached::ReadOn, protocol::DetachedDrain};
    use litellm_redis_store::{
        Number, cache_invalidation::Invalidation, spend_counters::SpendCounter,
    };
    use litellm_redis_testing::{RedisServer, eventually};
    use rstest::rstest;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;
    use crate::host::auth::keys::Held;

    #[rstest]
    #[case::unset("model_list: []\n", 60)]
    #[case::from_the_config_environment(
        "model_list: []\nenvironment_variables:\n  LITELLM_RATE_LIMIT_WINDOW_SIZE: \"3600\"\n",
        3600
    )]
    #[tokio::test]
    async fn the_key_limiter_reads_its_window_from_the_config_environment(
        #[case] yaml: &str,
        #[case] window_size: i64,
    ) {
        let config = Config::from_yaml(yaml).unwrap();

        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();

        assert_eq!(state.key_limiter.window_size(), window_size);
        state.close().await;
    }

    /// Tells when it was dropped.
    struct Dropped(Option<tokio::sync::oneshot::Sender<tokio::time::Instant>>);

    impl Drop for Dropped {
        fn drop(&mut self) {
            if let Some(dropped) = self.0.take() {
                let _ = dropped.send(tokio::time::Instant::now());
            }
        }
    }

    #[rstest]
    #[tokio::test(start_paused = true)]
    async fn a_shutdown_closes_a_stream_still_read_on_in_time_for_its_call_to_be_logged() {
        let config = Config::from_yaml("model_list: []\n").unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();
        let (dropped, dropped_at) = tokio::sync::oneshot::channel();
        let dropped = Dropped(Some(dropped));
        let silent = futures_util::stream::pending::<()>().inspect(move |()| {
            let _ = &dropped;
        });
        let drain = DetachedDrain {
            timeout: Duration::from_secs(600),
            limit: usize::MAX,
        };
        drop(ReadOn::new(silent, Some(drain)));
        let closing = tokio::time::Instant::now();

        state.close().await;

        assert_eq!(dropped_at.await.unwrap() - closing, READ_ON_AT_SHUTDOWN);
    }

    #[tokio::test]
    async fn a_jwks_url_that_redirects_is_not_followed() {
        let app = axum::Router::new()
            .route(
                "/jwks.json",
                axum::routing::get(|| async {
                    (
                        axum::http::StatusCode::FOUND,
                        [(axum::http::header::LOCATION, "/moved.json")],
                    )
                }),
            )
            .route(
                "/moved.json",
                axum::routing::get(|| async { axum::Json(json!({"keys": []})) }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/jwks.json", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        let config = Config::from_yaml("model_list: []\n").unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();

        let fetched = state.jwt_io.fetch_json(&url).await;

        assert!(fetched.is_err(), "{fetched:?}");
        state.close().await;
    }

    /// Serves an empty JWKS over TLS with a certificate no root signed, and answers its URL.
    async fn self_signed_jwks() -> String {
        let rcgen::CertifiedKey { cert, signing_key } =
            rcgen::generate_simple_self_signed(vec!["127.0.0.1".to_owned()]).unwrap();
        let key = rustls::pki_types::PrivateKeyDer::try_from(signing_key.serialize_der()).unwrap();
        let tls = rustls::ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(vec![cert.der().clone()], key)
            .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(tls));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("https://{}/jwks.json", listener.local_addr().unwrap());
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let Ok(mut stream) = acceptor.accept(stream).await else {
                    continue;
                };
                let _ = stream.read(&mut [0; 1024]).await;
                let _ = stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 12\r\nconnection: close\r\n\r\n{\"keys\": []}",
                    )
                    .await;
                let _ = stream.shutdown().await;
            }
        });
        url
    }

    #[tokio::test]
    async fn turning_certificate_verification_off_never_reaches_the_signing_keys() {
        crate::install_crypto_provider();
        let url = self_signed_jwks().await;
        let config =
            Config::from_yaml("model_list: []\nlitellm_settings:\n  ssl_verify: false\n").unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();

        let fetched = state.jwt_io.fetch_json(&url).await;

        assert_eq!(
            fetched.ok(),
            Some(litellm_gateway_auth_core::JsonFetch::TransportFailed)
        );
        state.close().await;
    }

    #[rstest]
    #[case::shrunk(
        "  user_api_key_cache_max_size: 2\n",
        "  user_api_key_cache_max_size: 1\n",
        false
    )]
    #[case::back_to_the_default("  user_api_key_cache_max_size: 1\n", "", true)]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_reload_resizes_the_auth_cache_it_keeps(
        #[case] booted: &str,
        #[case] reloaded: &str,
        #[case] first_kept: bool,
    ) {
        let held = Held::start().await;
        held.key("sk-first", json!({})).await;
        held.key("sk-second", json!({})).await;
        let config = |general_settings: &str| {
            Config::from_yaml(&format!(
                "model_list: []\ngeneral_settings:\n  database_url: {}\n{general_settings}",
                held.url()
            ))
            .unwrap()
        };
        let hash = |token: &str| Token::new(token).hash();
        let state = AppState::build(&config(booted), &Environment::default())
            .await
            .unwrap();
        let keys = state.auth_store.clone().unwrap();
        assert!(keys.loaded(&hash("sk-first")).await.unwrap().is_some());

        let next = state.next(&config(reloaded)).await.unwrap();
        assert!(keys.loaded(&hash("sk-second")).await.unwrap().is_some());

        assert_eq!(
            (
                keys.find_cached_key(&hash("sk-first")).await.is_some(),
                keys.find_cached_key(&hash("sk-second")).await.is_some()
            ),
            (first_kept, true)
        );
        next.close().await;
    }
    #[rstest]
    #[case::prometheus_system("litellm_settings:\n  service_callback: [prometheus_system]\n", true)]
    #[case::unset("", false)]
    #[tokio::test(flavor = "multi_thread")]
    async fn the_gateway_records_its_redis_and_database_calls_under_prometheus_system(
        #[case] settings: &str,
        #[case] recorded: bool,
    ) {
        let held = Held::start().await;
        let redis = RedisServer::start().await.unwrap();
        let config = Config::from_yaml(&format!(
            "{settings}general_settings:\n  database_url: {}\n  coordination_redis:\n    host: 127.0.0.1\n    port: {}\n",
            held.url(),
            redis.port()
        ))
        .unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();
        state
            .redis
            .coordination
            .as_ref()
            .unwrap()
            .ping()
            .await
            .unwrap();
        let store = state.auth_store.as_ref().unwrap();
        assert!(store.find_team("never-created").await.unwrap().is_none());

        let text = state.metrics.scrape(Vec::new());
        assert_eq!(
            (
                text.contains("litellm_redis_total_requests_total{redis=\"redis\"}"),
                text.contains("litellm_redis_latency_count{redis=\"redis\"}"),
                text.contains("litellm_postgres_total_requests_total{postgres=\"postgres\"}"),
                text.contains("litellm_postgres_latency_count{postgres=\"postgres\"}"),
            ),
            (recorded, recorded, recorded, recorded)
        );
        state.close().await;
    }

    #[rstest]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_spend_reset_another_pod_announces_reaches_the_counters_the_spend_log_charges() {
        let held = Held::start().await;
        let redis = RedisServer::start().await.unwrap();
        let config = Config::from_yaml(&format!(
            "general_settings:\n  database_url: {}\n  coordination_redis:\n    host: 127.0.0.1\n    port: {}\n",
            held.url(),
            redis.port()
        ))
        .unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();
        let counters = state.spend_logs.as_ref().unwrap().spend_counters().clone();
        let channel = CacheInvalidation::new(
            state.redis.coordination.clone().unwrap(),
            None,
            Handle::current(),
        );
        let team = SpendCounter::Team {
            team_id: "t".to_owned(),
            window: None,
        };
        let reset = |cache_key: String| Invalidation::Set {
            cache_key,
            value: Number::Float(0.0),
            ttl: Some(Number::Int(60)),
        };
        counters.set_local(&team, Number::Float(7.0), None).unwrap();

        eventually(async || {
            channel.publish(&reset(team.key()));
            channel.publish(&reset(team.floor_key()));
            let held = (
                counters.get_local(&team).unwrap(),
                counters.floor(&team).unwrap(),
            );
            (held == (Some(Number::Float(0.0)), Some(Number::Float(0.0)))).then_some(())
        })
        .await;
        state.close().await;
    }

    #[rstest]
    #[case::default("", 90)]
    #[case::configured("  proxy_batch_write_at: 60\n", 190)]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_committed_spend_counter_outlives_the_batch_write_that_holds_its_charges(
        #[case] batch_write_at: &str,
        #[case] ttl_seconds: u64,
    ) {
        let held = Held::start().await;
        let redis = RedisServer::start().await.unwrap();
        let config = Config::from_yaml(&format!(
            "general_settings:\n  database_url: {}\n{batch_write_at}  coordination_redis:\n    host: 127.0.0.1\n    port: {}\n",
            held.url(),
            redis.port()
        ))
        .unwrap();
        let state = AppState::build(&config, &Environment::default())
            .await
            .unwrap();
        let counters = state.spend_logs.as_ref().unwrap().spend_counters().clone();
        let committed = SpendCounter::Team {
            team_id: "t".to_owned(),
            window: None,
        }
        .committed_twin()
        .unwrap();

        counters
            .increment(&committed, Number::Float(1.0))
            .await
            .unwrap();

        let remaining: u64 = redis
            .cli(&["TTL", &committed.key()])
            .await
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(
            (ttl_seconds - 5..=ttl_seconds).contains(&remaining),
            "{remaining}s left"
        );
        state.close().await;
    }
}
