//! The pricing routes of the management API: price overrides, cost adjustments, the estimate and
//! the catalog versions (design §8.11.4, §8.8).

use std::sync::Arc;

use axum::Router;
use litellm_api_http::admin;
use litellm_api_http::session::PublicEdge;
use litellm_app::admin::catalog::CatalogAdmin;
use litellm_app::admin::pricing::PricingAdmin;
use litellm_app::inference::PromptCacheObservations;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::cost::catalog::IntegrityLimits;
use litellm_infra_postgres::admin_pricing::{PgCatalogAdminRepo, PgPricingAdminRepo};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_redis::prompt_cache::RedisPromptCache;
use litellm_infra_redis::{KeySpace, RedisClient};
use litellm_ports::secrets::{SubkeyPurpose, SubkeySource};

use crate::identity_wiring::{IdentityParts, PgAdminAuth, PgGate};

pub(crate) fn routes(
    parts: &IdentityParts<'_>,
    auth: &PgAdminAuth,
    edge: &PublicEdge,
    _gate: &PgGate,
    subkeys: &dyn SubkeySource,
) -> Router {
    let pricing = PricingAdmin::new(
        PgPricingAdminRepo::new(parts.pools),
        PgPricingAdminRepo::new(parts.pools),
        PgCatalogStore::new(parts.pools, Arc::new(UlidGen)),
        SystemClock,
        UlidGen,
    );
    let pricing = Arc::new(
        match prompt_cache_observations(parts.redis, parts.keys, subkeys) {
            Some(observations) => pricing.with_prompt_cache(observations),
            None => pricing,
        },
    );
    // The configuration was checked when the process started; the same source is built again here
    // for the on-demand refresh, through the same outbound client and URL policy as the job.
    let source = match parts.cfg.catalog_source(parts.http) {
        Ok(source) => source,
        Err(error) => {
            tracing::error!(%error, "the catalog source could not be built: refresh on demand is off");
            None
        }
    };
    let catalog = Arc::new(CatalogAdmin::new(
        PgCatalogAdminRepo::new(parts.pools, Arc::new(UlidGen)),
        PgCatalogStore::new(parts.pools, Arc::new(UlidGen)),
        source,
        IntegrityLimits::default(),
        UlidGen,
    ));
    admin::pricing::router(auth.clone(), pricing, edge.clone()).merge(admin::catalog::router(
        auth.clone(),
        catalog,
        edge.clone(),
    ))
}

/// The prompt-cache observations over Redis, fingerprinted under the subkey of the active KEK;
/// `None` (the prediction is off, the gateway runs) when that key cannot be derived.
pub(crate) fn prompt_cache_observations(
    redis: &RedisClient,
    keys: &KeySpace,
    subkeys: &dyn SubkeySource,
) -> Option<Arc<PromptCacheObservations>> {
    let store = Arc::new(RedisPromptCache::new(redis.clone(), keys.clone()));
    match PromptCacheObservations::new(store, subkeys) {
        Ok(observations) => Some(Arc::new(observations)),
        Err(error) => {
            tracing::error!(%error, "prompt_cache_fingerprint_key_unavailable");
            None
        }
    }
}

/// The newest prompt-cache fingerprint subkey, the key the cache plan of an autorouter baseline
/// request is fingerprinted under; `None` (the comparison turns uncertain, the gateway runs) when
/// it cannot be derived.
pub(crate) fn baseline_fingerprint_key(
    subkeys: &dyn SubkeySource,
) -> Option<zeroize::Zeroizing<[u8; 32]>> {
    match subkeys.subkeys(SubkeyPurpose::PromptCacheFingerprint) {
        Ok(keys) => keys.into_iter().next(),
        Err(error) => {
            tracing::error!(%error, "baseline_fingerprint_key_unavailable");
            None
        }
    }
}
