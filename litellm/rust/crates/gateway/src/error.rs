#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Http(#[from] litellm_http::Error),
    #[error(transparent)]
    Config(#[from] litellm_config_load::Error),
    #[error(transparent)]
    Environment(#[from] litellm_config::Error),
    #[error(transparent)]
    Redis(#[from] litellm_redis_resolve::Error),
    #[error(transparent)]
    RedisConnect(#[from] litellm_redis_connect::Error),
    #[error(transparent)]
    Database(#[from] litellm_db_resolve::Error),
    #[error(transparent)]
    DatabasePool(#[from] litellm_db::Error),
    #[error(transparent)]
    ModelCatalog(#[from] litellm_model_catalog::Error),
    #[error(transparent)]
    RouterConfig(#[from] litellm_router_core::ConfigError),
    #[error(transparent)]
    Router(#[from] litellm_router_core::Error),
    #[error(transparent)]
    Callback(#[from] crate::callbacks::Unregistrable),
    #[error(transparent)]
    Metrics(#[from] litellm_callbacks_prometheus::families::FamiliesError),
    #[error("MODEL_COST_MAP_MAX_SHRINK_RATIO must be between 0 and 1, got {0}")]
    ShrinkRatio(f64),
    #[error(transparent)]
    Secrets(#[from] litellm_secrets::Error),
    #[error(
        "the config sets {0}, which only the Python proxy enforces and which are not ported to Rust yet, so the \
         gateway cannot run without the Python proxy"
    )]
    PythonEnforced(crate::admit::PythonEnforcedSettings),
}
