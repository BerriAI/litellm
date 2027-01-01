//! The cost map the Rust app reads. It boots on the bundled map, as Python's import does, and
//! installs the remote one once a background refresh reads it. A local file needs no network, so
//! it is installed before the Rust app serves.

use litellm_config::{Config, Environment};
use litellm_http::ClientVariant;
use litellm_model_catalog::IntegrityLimits;
use litellm_model_catalog_refresh::{
    Access, DEFAULT_REGISTRY_URL, FALLBACK_REGISTRY_URL, GcsAccess, Remote, RemoteSource,
    RetryPolicy, S3Access, names_a_local_file, refresh,
};
use litellm_secret_value::SecretValue;

use crate::{AppState, Error};

/// Where the Rust app looks for a newer cost map than the bundled one.
pub struct CostMapRefresh {
    url: SecretValue,
    source: RemoteSource,
    limits: IntegrityLimits,
    local_file: bool,
}

impl CostMapRefresh {
    /// `None` when `LITELLM_LOCAL_MODEL_COST_MAP`, or `LITELLM_OFFLINE_MODE` with a URL other than `file://`,
    /// keeps the bundled map.
    pub fn new(
        config: &Config,
        environment: &Environment,
        state: &AppState,
    ) -> Result<Option<Self>, Error> {
        let url = config
            .litellm_settings
            .model_cost_map_url
            .clone()
            .unwrap_or_else(|| SecretValue::new(DEFAULT_REGISTRY_URL));
        let Remote::At(url) = Remote::new(
            url,
            environment.litellm_local_model_cost_map.0,
            environment.litellm_offline_mode.0,
        ) else {
            return Ok(None);
        };
        let limits = limits(environment)?;
        let inference = &state.inference;
        let mut http = inference.http.clone();
        if http.user_agent.is_none() {
            http.user_agent = Some(format!("litellm-proxy/{}", env!("CARGO_PKG_VERSION")));
        }
        let client = inference
            .resources
            .pool
            .client(&http, ClientVariant::Provider)?;
        let access = Access {
            s3: S3Access::Environment {
                region: environment.aws_region_name.clone(),
            },
            gcs: GcsAccess::Environment,
        };
        let mut source = RemoteSource::new(url.expose(), client, access, RetryPolicy::DEFAULT);
        if url.expose() == DEFAULT_REGISTRY_URL {
            source = source.with_fallback_url(FALLBACK_REGISTRY_URL);
        }
        Ok(Some(Self {
            local_file: names_a_local_file(url.expose()),
            url,
            source,
            limits,
        }))
    }
}

/// `MODEL_COST_MAP_MIN_MODEL_COUNT` and `MODEL_COST_MAP_MAX_SHRINK_RATIO` over the defaults every
/// host shares.
fn limits(environment: &Environment) -> Result<IntegrityLimits, Error> {
    let count = environment
        .model_cost_map_min_model_count
        .map(|count| count as usize);
    IntegrityLimits::over_default(count, environment.model_cost_map_max_shrink_ratio)
        .map_err(Error::ShrinkRatio)
}

impl CostMapRefresh {
    /// Installs a local file before returning, within the fetch timeout, and leaves any other
    /// source to a background refresh.
    pub async fn start(self, state: AppState) {
        match self.local_file {
            true => self.run(state).await,
            false => {
                litellm_call_scope::spawn_detached(self.run(state));
            }
        }
    }

    /// Fetches the remote map once and installs it, or keeps the one the Rust app reads.
    pub async fn run(self, state: AppState) {
        match refresh(&self.source, self.limits)
            .await
            .or_kept(self.url.expose())
        {
            Ok(cost_map) => {
                let models = cost_map.catalog().model_count();
                state.inference.install(cost_map);
                tracing::info!(models, "installed the remote model cost map");
            }
            Err(kept) => tracing::warn!(
                reason = %kept.reason,
                "the remote model cost map was not installed, keeping the one in use"
            ),
        }
    }
}
