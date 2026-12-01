//! The passthrough endpoint, provider spec attestation and plugin routes of the management API
//! (design §8.11.4, §8.18.9, §7.4.6, §6.2).

use std::sync::Arc;

use axum::Router;
use litellm_api_http::admin::{passthrough, plugins, provider_specs};
use litellm_api_http::session::PublicEdge;
use litellm_app::UlidGen;
use litellm_app::admin::passthrough::{PassthroughAdmin, TargetCheck};
use litellm_app::admin::plugins::PluginsAdmin;
use litellm_app::admin::provider_specs::ProviderSpecsAdmin;
use litellm_infra_http::UrlPolicy;
use litellm_infra_postgres::admin_passthrough::PgPassthroughAdminRepo;
use litellm_infra_postgres::admin_plugins::PgPluginAdminRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::spec_attestations::PgSpecAttestationRepo;
use litellm_infra_providers_compat::spec_source::CatalogActiveSpecs;

use crate::identity_wiring::{IdentityParts, PgAdminAuth, PgGate};
use crate::p4_wiring::builtin_routes;

fn check(policy: UrlPolicy) -> TargetCheck {
    Arc::new(move |url| policy.check_url(url).is_ok())
}

pub(crate) fn routes(
    parts: &IdentityParts<'_>,
    auth: &PgAdminAuth,
    edge: &PublicEdge,
    _gate: &PgGate,
) -> Router {
    let specs = Arc::new(ProviderSpecsAdmin::new(
        CatalogActiveSpecs::new(PgCatalogStore::new(parts.pools, Arc::new(UlidGen))),
        PgSpecAttestationRepo::new(parts.pools),
    ));
    let instances = Arc::new(PluginsAdmin::new(
        PgPluginAdminRepo::new(parts.pools),
        PgIdempotencyRepo::new(parts.pools),
        UlidGen,
    ));
    let rest = provider_specs::router(auth.clone(), specs, edge.clone()).merge(plugins::router(
        auth.clone(),
        instances,
        edge.clone(),
    ));
    // Without the table of the routes the gateway serves itself, an endpoint cannot be checked
    // against it: the endpoint routes are left out (fail closed).
    let builtin = match builtin_routes() {
        Ok(builtin) => builtin,
        Err(error) => {
            tracing::error!(%error, "the built-in route table is unusable: passthrough endpoint management is off");
            return rest;
        }
    };
    let endpoints = Arc::new(PassthroughAdmin::new(
        PgPassthroughAdminRepo::new(parts.pools),
        PgIdempotencyRepo::new(parts.pools),
        UlidGen,
        builtin,
        check(UrlPolicy::public_only()),
        check(parts.cfg.http.global_url_policy()),
    ));
    rest.merge(passthrough::router(auth.clone(), endpoints, edge.clone()))
}
