//! The passthrough endpoint, provider spec attestation and plugin routes of the management API
//! (design §8.11.4, §8.18.9, §7.4.6, §6.2).

use std::sync::Arc;

use axum::Router;
use litellm_api_http::admin::{
    passthrough, plugins, provider_specs, ui_plugins as ui_plugin_admin,
};
use litellm_api_http::session::PublicEdge;
use litellm_app::admin::passthrough::{PassthroughAdmin, TargetCheck};
use litellm_app::admin::plugins::PluginsAdmin;
use litellm_app::admin::provider_specs::ProviderSpecsAdmin;
use litellm_app::platform::ui_plugins::{CredentialPluginKeys, UiPluginSettings, UiPlugins};
use litellm_app::{SystemClock, UlidGen};
use litellm_infra_http::ClientTimeouts;
use litellm_infra_http::UrlPolicy;
use litellm_infra_http::ui_plugin::HttpPluginUpstream;
use litellm_infra_postgres::admin_passthrough::PgPassthroughAdminRepo;
use litellm_infra_postgres::admin_plugins::PgPluginAdminRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::spec_attestations::PgSpecAttestationRepo;
use litellm_infra_postgres::ui_plugins::PgUiPluginRepo;
use litellm_infra_providers_compat::spec_source::CatalogActiveSpecs;
use litellm_infra_secrets::KeyRingSubkeys;

use crate::identity_wiring::{Api, IdentityParts, PgAdminAuth, PgGate};
use crate::p4_wiring::builtin_routes;

fn check(policy: UrlPolicy) -> TargetCheck {
    Arc::new(move |url| policy.check_url(url).is_ok())
}

pub(crate) fn routes(
    parts: &IdentityParts<'_>,
    auth: &PgAdminAuth,
    edge: &PublicEdge,
    _gate: &PgGate,
    (subkeys, api): (&Arc<KeyRingSubkeys>, &Arc<Api>),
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
    let plugin_registry = Arc::new(UiPlugins::new(
        (
            PgUiPluginRepo::new(parts.pools),
            CredentialPluginKeys::new(
                Arc::clone(parts.credentials),
                Arc::clone(parts.resolver),
                parts.snapshot.clone(),
            ),
            HttpPluginUpstream::new(
                parts.http.clone(),
                parts.cfg.http.global_url_policy(),
                ClientTimeouts {
                    connect: parts.cfg.http.connect_timeout(),
                    total: Some(parts.cfg.http.request_timeout()),
                },
                parts.cfg.ui_plugins.max_body_bytes(),
            ),
        ),
        (Arc::clone(subkeys), SystemClock, UlidGen),
        UiPluginSettings {
            console_origin: parts.cfg.server.public_base_url().cloned(),
            target_check: check(parts.cfg.http.global_url_policy()),
            custom_key_headers: parts.cfg.ui_plugins.custom_key_headers(),
            claim_lifetime_seconds: parts.cfg.ui_plugins.claim_lifetime_seconds(),
            max_body_bytes: parts.cfg.ui_plugins.max_body_bytes(),
        },
    ));
    let rest = provider_specs::router(auth.clone(), specs, edge.clone())
        .merge(plugins::router(auth.clone(), instances, edge.clone()))
        .merge(ui_plugin_admin::router(
            auth.clone(),
            Arc::clone(&plugin_registry),
            edge.clone(),
        ))
        .merge(litellm_api_http::ui_plugins::router(
            auth.clone(),
            plugin_registry,
            edge.clone(),
            Arc::clone(api),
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
