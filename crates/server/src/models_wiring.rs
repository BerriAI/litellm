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
use crate::startup::{Exit, StartupError, fail};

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

pub(crate) fn routes(parts: ModelsParts<'_>) -> Result<Router, StartupError> {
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
    let public_directory = Arc::clone(&directory);
    let prices_snapshot = snapshot.clone();
    // The snapshot catalog already has the price overrides laid over it, an organization's own
    // over the catalog it prices its private deployments from.
    let prices = Arc::new(
        move |owner: Option<litellm_domain::ids::OrgId>,
              provider: &str,
              model: &str,
              family: litellm_domain::usage::detail::EndpointFamily| {
            prices_snapshot
                .load()
                .catalog_for(owner)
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
    let models = Arc::new(
        ModelsAdmin::new(
            PgModelAdminRepo::new(pools),
            tenancy(),
            gate.clone(),
            UlidGen,
            Arc::clone(&directory) as _,
            prices,
            Arc::new(ReachabilityProbe::new(outbound)),
        )
        .with_info(Arc::new(catalog_info(snapshot.clone()))),
    );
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
        cfg.request_log.pattern_limits(),
    );
    let routing = Arc::new(RoutingAdmin::new(
        PgModelAdminRepo::new(pools),
        UlidGen,
        settings,
    ));
    let (blog, presets) = cfg.public_catalog.remote_documents(http).map_err(fail(
        "public_catalog",
        Exit::Config,
        "public_catalog_invalid",
    ))?;
    let release_sources = cfg.public_catalog.release_documents(http).map_err(fail(
        "public_catalog",
        Exit::Config,
        "public_catalog_invalid",
    ))?;
    let release_check = admin::release_check::router(
        auth.clone(),
        Arc::new(litellm_app::admin::release_check::ReleaseCheck::new(
            PgSettingsRepo::new(pools),
            release_sources,
        )),
        edge.clone(),
    );
    let public_catalog = litellm_api_http::public_catalog::router(
        Arc::new(
            litellm_app::admin::public_catalog::PublicCatalog::new(
                PgSettingsRepo::new(pools),
                Arc::clone(&public_directory) as Arc<dyn litellm_ports::admin::ProviderDirectory>,
                litellm_infra_postgres::catalog::PgPublicCostMap::new(pools),
                blog,
                presets,
                litellm_app::admin::public_catalog::BLOG_POSTS_TTL,
            )
            .with_cost_map_limit(cfg.public_catalog.cost_map_max_bytes),
        ),
        identity.public_limiter(),
        edge.clone(),
    );
    Ok(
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
            .merge(release_check)
            .merge(public_catalog),
    )
}

/// The catalog entry of a model as the group listing shows it: text token rates and capabilities.
pub(crate) fn catalog_info(
    snapshot: SnapshotHandle,
) -> impl Fn(
    Option<litellm_domain::ids::OrgId>,
    &str,
    &str,
) -> Option<litellm_app::admin::models::ModelInfo>
+ Send
+ Sync {
    move |owner, provider, model| {
        let loaded = snapshot.load();
        let entry = lookup(loaded.catalog_for(owner)?, provider, model)?;
        let rate = |meter: litellm_domain::cost::meter::Meter| {
            entry
                .lowered
                .prices
                .online_base_rates()
                .find(|(m, _)| **m == meter)
                .map(|(_, price)| price.per_unit().to_string())
        };
        let capabilities = &entry.capabilities;
        Some(litellm_app::admin::models::ModelInfo {
            mode: capabilities.mode.clone(),
            input_cost_per_token: rate(litellm_domain::cost::meter::Meter::TEXT_INPUT),
            output_cost_per_token: rate(litellm_domain::cost::meter::Meter::Output(
                litellm_domain::cost::meter::OutputUnit::Token(
                    litellm_domain::cost::meter::TokenKind::Text,
                ),
            )),
            max_input_tokens: capabilities.max_input_tokens,
            max_output_tokens: capabilities.max_output_tokens,
            supports: capabilities.supports.iter().cloned().collect(),
            deprecation_date: capabilities.deprecation_date.map(|d| d.to_string()),
        })
    }
}
