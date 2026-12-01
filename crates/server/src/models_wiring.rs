//! The model, deployment, credential and routing routes of the management API (design §8.11.4;
//! plan P10 Tasks 16 to 18). They need the adapter registry, which exists only after the
//! inference side is built, so they are mounted from `startup` next to the other platform routes.

use std::sync::Arc;

use axum::Router;
use litellm_api_http::admin;
use litellm_app::UlidGen;
use litellm_app::admin::credentials::CredentialsAdmin;
use litellm_app::admin::models::{
    ModelsAdmin, ReachabilityProbe, RegistryDirectory, family_priced,
};
use litellm_app::admin::routing::RoutingAdmin;
use litellm_app::admin::settings::SettingsAdmin;
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::catalog::lookup;
use litellm_app::config::SnapshotHandle;
use litellm_app::providers::aliases::AliasTable;
use litellm_app::secrets::CredentialService;
use litellm_infra_http::{HttpAgentOutbound, HttpClients};
use litellm_infra_postgres::admin_models::PgModelAdminRepo;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::settings::PgSettingsRepo;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_secrets::KeyRing;
use litellm_ports::provider::ProviderRegistry;

use crate::config::BootstrapConfig;
use crate::identity_wiring::Identity;

/// What the model routes are assembled from.
pub(crate) struct ModelsParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) identity: &'a Identity,
    pub(crate) pools: &'a PgPools,
    pub(crate) http: &'a HttpClients,
    pub(crate) credentials: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) registry: &'a Arc<ProviderRegistry>,
    pub(crate) aliases: &'a AliasTable,
}

pub(crate) fn routes(parts: ModelsParts<'_>) -> Router {
    let ModelsParts {
        cfg,
        identity,
        pools,
        http,
        credentials,
        snapshot,
        registry,
        aliases,
    } = parts;
    let license = identity.license();
    let auth = identity.admin_auth();
    let edge = identity.edge();
    let gate = identity.gate.clone();
    let tenancy = || Tenancy::new(PgTenancyRepo::new(pools), UlidGen, license.clone());
    let directory = Arc::new(RegistryDirectory::new(
        Arc::clone(registry),
        aliases.providers(),
    ));
    let prices_snapshot = snapshot.clone();
    // The snapshot catalog already has the price overrides laid over it.
    let prices = Arc::new(
        move |provider: &str,
              model: &str,
              family: litellm_domain::usage::detail::EndpointFamily| {
            prices_snapshot
                .load()
                .catalog
                .as_deref()
                .is_some_and(|catalog| {
                    lookup(catalog, provider, model)
                        .is_some_and(|entry| family_priced(&entry.lowered.prices, family))
                })
        },
    );
    let outbound = Arc::new(HttpAgentOutbound::new(
        Arc::new(http.clone()),
        cfg.http.private_networks(),
    ));
    let models = Arc::new(ModelsAdmin::new(
        PgModelAdminRepo::new(pools),
        tenancy(),
        gate.clone(),
        UlidGen,
        Arc::clone(&directory) as _,
        prices,
        Arc::new(ReachabilityProbe::new(outbound)),
    ));
    let credential_routes = Arc::new(CredentialsAdmin::new(
        PgModelAdminRepo::new(pools),
        Arc::clone(credentials),
        PgKekStore::new(pools),
        tenancy(),
        UlidGen,
        directory,
    ));
    let settings = SettingsAdmin::new(
        PgSettingsRepo::new(pools),
        UlidGen,
        gate,
        cfg.retention.body_retention_cap_days,
    );
    let routing = Arc::new(RoutingAdmin::new(
        PgModelAdminRepo::new(pools),
        UlidGen,
        settings,
    ));
    admin::models::router(auth.clone(), Arc::clone(&models), edge.clone())
        .merge(admin::deployments::router(
            auth.clone(),
            models,
            edge.clone(),
        ))
        .merge(admin::credentials::router(
            auth.clone(),
            credential_routes,
            edge.clone(),
        ))
        .merge(admin::routing::router(auth, routing, edge))
}
