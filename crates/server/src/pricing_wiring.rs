//! The pricing routes of the management API: price overrides, cost adjustments, the estimate and
//! the catalog versions (design §8.11.4, §8.8).

use std::sync::Arc;

use axum::Router;
use litellm_api_http::admin;
use litellm_api_http::session::PublicEdge;
use litellm_app::admin::catalog::CatalogAdmin;
use litellm_app::admin::pricing::PricingAdmin;
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::cost::catalog::IntegrityLimits;
use litellm_infra_postgres::admin_pricing::{PgCatalogAdminRepo, PgPricingAdminRepo};
use litellm_infra_postgres::catalog::PgCatalogStore;

use crate::identity_wiring::{IdentityParts, PgAdminAuth, PgGate};

pub(crate) fn routes(
    parts: &IdentityParts<'_>,
    auth: &PgAdminAuth,
    edge: &PublicEdge,
    _gate: &PgGate,
) -> Router {
    let pricing = Arc::new(PricingAdmin::new(
        PgPricingAdminRepo::new(parts.pools),
        PgPricingAdminRepo::new(parts.pools),
        PgCatalogStore::new(parts.pools, Arc::new(UlidGen)),
        SystemClock,
        UlidGen,
    ));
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
