//! `/admin/v1` identity resources and the skeleton (plan Task 29; design §8.11, §8.21.14; D1,
//! D36, D40): the real authentication chain (master key break-glass after bootstrap, console
//! sessions with CSRF), the real use cases over PostgreSQL and Redis, driven in process through
//! `tower::ServiceExt::oneshot`.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use crate::infra_identity::webhook::loopback_policy;
use axum::Router;
use http::{Method, StatusCode};
use litellm_api_http::admin::extract::AdminAuth;
use litellm_api_http::admin::me::playground_router;
use litellm_api_http::admin::{AdminState, InvitationCreation, router as admin_router};
use litellm_api_http::auth_v1::{AuthV1State, router as auth_router};
use litellm_app::admin::keys::{KeyRequest, KeyStores, Keys, OwnerRef};
use litellm_app::auth::bootstrap::Bootstrapper;
use litellm_app::auth::{AuthConfig, Authenticator};
use litellm_app::config::{ReloadConfig, Reloader};
use litellm_app::identity::api_auth::ApiAuthenticator;
use litellm_app::identity::diagnostics::ProviderDiagnostics;
use litellm_app::identity::domains::{EmailDomains, IdentityLinks};
use litellm_app::identity::providers::ProviderAdmin;
use litellm_app::identity::scim::{Scim, ScimStores};
use litellm_app::identity::sso::SsoError;
use litellm_app::license::{Gate, GateCounters, LicenseApi};
use litellm_app::{OsSecretRng, SystemClock, UlidGen};
use litellm_domain::authz::{Caller, KeyScope, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{ApiKeyId, IdentityProviderId, UserId};
use litellm_domain::keys::RotationPolicy;
use litellm_infra_http::TxtResolver;
use litellm_infra_identity::saml::BergshamraSamlVerifier;
use litellm_infra_identity::{
    Argon2Hasher, HttpIntrospector, HttpWebhookClient, IntrospectionSettings, JwtSettings,
    JwtVerifier, OidcSettings, OpenIdClient,
};
use litellm_infra_postgres::auth::PgPrincipalRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::identity::{PgDomainRepo, PgUserIdentityRepo};
use litellm_infra_postgres::keys::PgKeyRepo;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::scim::PgScimRepo;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_redis::RedisFlowStore;
use litellm_infra_redis::{KeySpace, RedisLimiter};
use litellm_ports::identity::{
    AuthWebhookClient, ClientCertificate, IdpError, ProviderRow, SsoWebhookClient,
    WebhookCredentials,
};
use litellm_ports::identity::{LoginRepo, PasswordHasher};
use litellm_ports::tenancy::{Actor, NewMembership, NewOrg, NewUser};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use ulid::Ulid;
use url::Url;

use super::onboarding::{Recording, build_onboarding};
use super::{
    BASE_URL, Base, PASSWORD, Req, Secrets, audit, body_bytes, body_json, cookie_named, edge,
};
use crate::support::bounded;

pub(super) const MASTER: &str = "master-break-glass-test-key-000000001";
pub(super) const ADMIN_EMAIL: &str = "first-admin@example.test";
pub(super) const ADMIN_PASSWORD: &str = "initial-admin-password";
const SESSION_COOKIE: &str = "__Host-litellm_session";

/// The services of `/admin/v1` over one test database, behind the routes of `/auth/v1` that sign
/// a user in.
pub(super) struct AdminRig {
    pub(super) base: Base,
    pub(super) app: Router,
    /// The management routes with the hosted admin MCP mounted under another configuration
    /// (`app` mounts it with `admin_mcp::config()`).
    pub(super) admin_mcp: super::admin_mcp::Mount,
    pub(super) delivery: Recording,
    pub(super) plugins: super::admin_ui_plugins::Handles,
    /// The gateway authorization server's grants and keys; its admission is attached to the
    /// authenticator, so a token it issues is admitted at `/admin/v1`.
    pub(super) oauth: crate::app::oauth::support::Rig,
    /// The receiver the sample integrations deliver to; it lives as long as the rig.
    pub(super) webhook: litellm_test_suite::fake_destination::FakeDestination,
    /// The sandbox runner behind the sample instance routes; an instance listed here is live.
    pub(super) sandbox_runner: super::admin_mcp_stdio::FakeRunner,
    /// The sealer and credential rows behind the sample JWT signer servers' signing-key routes.
    pub(super) signing: crate::http_mcp::admin_servers::SampleSigning,
    /// The remote catalog servers of the sample rig; they live as long as the rig.
    _remote: Option<super::admin_collab_remote::Remote>,
}

struct NoWebhookSecrets;

impl WebhookCredentials for NoWebhookSecrets {
    async fn hmac_key(&self, _p: &ProviderRow) -> Result<SecretValue, IdpError> {
        Err(IdpError::Unavailable)
    }

    async fn client_certificate(
        &self,
        _p: &ProviderRow,
    ) -> Result<Option<ClientCertificate>, IdpError> {
        Ok(None)
    }
}

type DiagnosticsOf<W> = ProviderDiagnostics<
    PgIdentityRepo,
    OpenIdClient,
    JwtVerifier,
    Secrets,
    HttpIntrospector,
    W,
    RedisFlowStore,
>;

type Diagnostics = ProviderDiagnostics<
    PgIdentityRepo,
    OpenIdClient,
    JwtVerifier,
    Secrets,
    HttpIntrospector,
    HttpWebhookClient<NoWebhookSecrets>,
    RedisFlowStore,
>;

fn diagnostics(base: &Base) -> Diagnostics {
    diagnostics_with(
        base,
        HttpWebhookClient::with_policy(&base.http, loopback_policy(), NoWebhookSecrets),
        &Url::parse(BASE_URL).unwrap(),
    )
    .unwrap()
}

pub(super) fn diagnostics_with<W: AuthWebhookClient + SsoWebhookClient>(
    base: &Base,
    webhook: W,
    public_base_url: &Url,
) -> Result<DiagnosticsOf<W>, SsoError> {
    let oidc = OidcSettings {
        platform_policy: loopback_policy(),
        jwks_refresh_cooldown: Duration::ZERO,
        ..OidcSettings::default()
    };
    let jwt = JwtSettings {
        platform_policy: loopback_policy(),
        jwks_refresh_cooldown: Duration::ZERO,
        ..JwtSettings::default()
    };
    let introspection = IntrospectionSettings {
        platform_policy: loopback_policy(),
        ..IntrospectionSettings::default()
    };
    ProviderDiagnostics::new(
        base.directory.clone(),
        OpenIdClient::with_settings(base.http.clone(), oidc),
        JwtVerifier::with_settings(base.http.clone(), jwt),
        Secrets(Some(SecretValue::new("diagnostics-client-secret"))),
        HttpIntrospector::with_settings(base.http.clone(), introspection),
        webhook,
        Arc::new(BergshamraSamlVerifier::new()),
        base.flows(),
        base.license.clone(),
        public_base_url,
    )
}

/// A signed-in console user: the cookies of the session and the CSRF token to echo.
pub(super) struct Browser {
    cookies: String,
    csrf: String,
}

impl Browser {
    pub(super) fn get(&self, uri: &str) -> Req {
        Req::get(uri).cookie(&self.cookies)
    }

    pub(super) fn write(&self, method: Method, uri: &str) -> Req {
        Req::new(method, uri)
            .cookie(&self.cookies)
            .header("x-csrf-token", &self.csrf)
    }

    /// The session cookies without the CSRF header: what a script that cannot read the console's
    /// CSRF cookie sends.
    pub(super) fn write_without_csrf(&self, method: Method, uri: &str) -> Req {
        Req::new(method, uri).cookie(&self.cookies)
    }
}

impl AdminRig {
    pub(super) async fn new(case: &str) -> AdminRig {
        AdminRig::with_invitations(case, InvitationCreation::Mounted).await
    }

    pub(super) async fn with_invitations(case: &str, creation: InvitationCreation) -> AdminRig {
        AdminRig::build(case, creation, None, false, false).await
    }

    /// A rig whose management calls are counted against `limits` per principal.
    pub(super) async fn with_throttle(
        case: &str,
        limits: litellm_app::admin::throttle::AdminThrottleConfig,
    ) -> AdminRig {
        AdminRig::build(
            case,
            InvitationCreation::Mounted,
            Some(limits),
            false,
            false,
        )
        .await
    }

    /// A rig whose gateway runs in maintenance mode: ledger imports are accepted.
    pub(super) async fn in_maintenance(case: &str) -> AdminRig {
        AdminRig::build(case, InvitationCreation::Mounted, None, true, false).await
    }

    /// The rig of the sample runner (`admin_samples`): in maintenance mode, and the remote catalog
    /// sources of a price catalog refresh and a beta header reload serve documents
    /// (`admin_collab_remote`).
    pub(super) async fn for_samples(case: &str) -> AdminRig {
        AdminRig::build(case, InvitationCreation::Mounted, None, true, true).await
    }

    async fn build(
        case: &str,
        creation: InvitationCreation,
        throttle: Option<litellm_app::admin::throttle::AdminThrottleConfig>,
        maintenance: bool,
        samples: bool,
    ) -> AdminRig {
        let base = Base::new(case).await;
        let remote = if samples {
            Some(super::admin_collab_remote::start().await)
        } else {
            None
        };
        let public_edge = edge(&[], true, None);
        let source = PgSnapshotSource::new(
            &base.pools,
            SecretValue::new(base._db.url()),
            format!("litellm-test-http-admin-{}", Ulid::new()),
        );
        let (mut reloader, snapshot) = Reloader::new(
            source,
            PgCatalogStore::new(&base.pools, Arc::new(UlidGen)),
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        reloader.start().await.unwrap();
        let limiter = RedisLimiter::new(
            base.client.clone(),
            KeySpace::new(base.redis.prefix()),
            Duration::from_secs(30),
        );
        let authenticator = Arc::new(
            Authenticator::new(
                PgPrincipalRepo::new(&base.pools),
                limiter,
                snapshot.clone(),
                SystemClock,
                UlidGen,
                AuthConfig {
                    master_key: Some(SecretValue::new(MASTER)),
                    break_glass: true,
                    ..AuthConfig::default()
                },
            )
            .unwrap(),
        );
        let gate = || {
            Gate::new(
                base.license.clone(),
                PgLicenseRepo::new(&base.pools, Arc::new(UlidGen)),
                UlidGen,
                Arc::new(GateCounters::default()),
            )
        };
        let providers = Arc::new(ProviderAdmin::new(
            base.identity.clone(),
            gate(),
            base.license.clone(),
            UlidGen,
            Arc::new(BergshamraSamlVerifier::new()),
        ));
        let scim = Arc::new(Scim::new(
            ScimStores {
                repo: PgScimRepo::new(&base.pools, Arc::new(UlidGen)),
                identity: base.identity.clone(),
                directory: base.directory.clone(),
                gate: gate(),
                license: base.license.clone(),
            },
            UlidGen,
            SystemClock,
            OsSecretRng,
            BASE_URL,
        ));
        let license_flows = Arc::new(LicenseApi::new(
            Arc::clone(&base.service),
            Arc::clone(&providers),
        ));
        let (invitations, delivery) = build_onboarding(&base);
        let api = Arc::new(ApiAuthenticator::new(Arc::clone(&authenticator)));
        let oauth = crate::app::oauth::support::rig();
        assert!(api.attach_admin_tokens(Arc::new(crate::app::oauth::admission::admission(&oauth))));
        let admin_auth = AdminAuth::new(
            Arc::clone(&api),
            Arc::clone(&base.sessions),
            public_edge.clone(),
        );
        let admin_auth = match throttle {
            Some(limits) => admin_auth.with_throttle(Arc::new(
                litellm_app::admin::throttle::AdminThrottle::new(
                    Arc::new(RedisLimiter::new(
                        base.client.clone(),
                        KeySpace::new(base.redis.prefix()),
                        Duration::from_secs(30),
                    )),
                    limits,
                ),
            )),
            None => admin_auth,
        };
        let state = AdminState {
            auth: admin_auth.clone(),
            bootstrap: Arc::new(Bootstrapper::new(
                Arc::clone(&authenticator),
                Argon2Hasher::new(),
            )),
            license: Arc::clone(&license_flows),
            providers,
            scim,
            domains: Arc::new(EmailDomains::new(
                PgDomainRepo::new(&base.pools, Arc::new(UlidGen)),
                TxtResolver::system().unwrap(),
                UlidGen,
            )),
            identities: Arc::new(IdentityLinks::new(
                PgUserIdentityRepo::new(&base.pools),
                UlidGen,
                base.license.clone(),
            )),
            sessions: Arc::clone(&base.sessions),
            invitations,
            local: base.local_login(),
            diagnostics: Arc::new(diagnostics(&base)),
            invitation_creation: creation,
            edge: public_edge.clone(),
        };
        let public = auth_router(AuthV1State {
            sso: base.sso(),
            local: base.local_login(),
            sessions: Arc::clone(&base.sessions),
            edge: public_edge.clone(),
        });
        let admin_auth_for_keys = admin_auth.clone();
        let playground_keys = Arc::new(Keys::new(
            KeyStores {
                repo: PgKeyRepo::new(&base.pools),
                idempotency: PgIdempotencyRepo::new(&base.pools),
                tenancy: PgTenancyRepo::new(&base.pools),
            },
            OsSecretRng,
            SystemClock,
            UlidGen,
            RotationPolicy::default(),
            gate(),
        ));
        let budgets = Arc::new(litellm_app::admin::budgets::BudgetAdmin::new(
            litellm_infra_postgres::billing::PgBillingRepo::new(
                &base.pools,
                litellm_infra_postgres::billing::BillingConfig {
                    lease_ttl: Duration::from_secs(600),
                    accrual_lookback_days: 7,
                },
                Arc::new(UlidGen),
            ),
            litellm_infra_postgres::budgets::PgBudgetReadRepo::new(&base.pools),
            PgTenancyRepo::new(&base.pools),
            SystemClock,
        ));
        let budget_routes = litellm_api_http::admin::budgets::router(
            admin_auth.clone(),
            budgets,
            public_edge.clone(),
        );
        let external_log_routes = litellm_api_http::admin::external_logs::router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::external_logs::ExternalLogs::new(
                litellm_infra_postgres::integrations::PgExternalLogRepo::new(&base.pools),
                UlidGen,
            )),
            public_edge.clone(),
        );
        let billing_import_routes = litellm_api_http::admin::billing_import::router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::billing_import::BillingImport::new(
                litellm_infra_postgres::billing::PgBillingRepo::new(
                    &base.pools,
                    litellm_infra_postgres::billing::BillingConfig {
                        lease_ttl: Duration::from_secs(600),
                        accrual_lookback_days: 7,
                    },
                    Arc::new(UlidGen),
                ),
                PgIdempotencyRepo::new(&base.pools),
                UlidGen,
                maintenance,
                10,
            )),
            public_edge.clone(),
        );
        let settings = Arc::new(
            litellm_app::admin::settings::SettingsAdmin::new(
                litellm_infra_postgres::settings::PgSettingsRepo::new(&base.pools),
                UlidGen,
                gate(),
                30,
                Default::default(),
            )
            .with_global_groups(Arc::new(
                litellm_infra_postgres::admin_models::PgModelAdminRepo::new(&base.pools),
            )),
        );
        let settings_routes = litellm_api_http::admin::settings::router(
            admin_auth.clone(),
            Arc::clone(&settings),
            public_edge.clone(),
        )
        .merge(litellm_api_http::admin::settings::public_router(settings));
        let request_logs = Arc::new(litellm_app::admin::request_logs::RequestLogAdmin::new(
            litellm_infra_postgres::request_log::PgRequestLogQuery::new(
                &base.pools,
                Duration::from_secs(10),
            ),
            Arc::new(RequestLogMask),
            UlidGen,
            SystemClock,
        ));
        let release_check_routes = litellm_api_http::admin::release_check::router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::release_check::ReleaseCheck::new(
                litellm_infra_postgres::settings::PgSettingsRepo::new(&base.pools),
                Some(super::admin_release_check::canned_sources()),
            )),
            public_edge.clone(),
        );
        let request_log_routes = litellm_api_http::admin::request_logs::router(
            admin_auth.clone(),
            request_logs,
            public_edge.clone(),
        )
        .merge(litellm_api_http::admin::analytics::router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::analytics::AnalyticsAdmin::new(
                litellm_infra_postgres::request_log::PgAnalytics::new(
                    &base.pools,
                    Duration::from_secs(10),
                ),
            )),
            public_edge.clone(),
        ));
        let key_views = Arc::new(litellm_app::admin::key_views::KeyViews::new(
            litellm_infra_postgres::admin_keys::PgKeyAdminRepo::new(&base.pools),
            PgIdempotencyRepo::new(&base.pools),
            PgKeyRepo::new(&base.pools),
            PgTenancyRepo::new(&base.pools),
            SystemClock,
            UlidGen,
            gate(),
        ));
        let key_view_routes = litellm_api_http::admin::keys::views_router(
            admin_auth.clone(),
            key_views,
            public_edge.clone(),
        );
        let ui_config_routes = {
            let sso = base.sso();
            let auth = Arc::clone(&authenticator);
            let settings = litellm_infra_postgres::settings::PgSettingsRepo::new(&base.pools);
            litellm_api_http::ui_config::router(Arc::new(litellm_api_http::ui_config::FnUiConfig(
                move || {
                    let sso = Arc::clone(&sso);
                    let auth = Arc::clone(&auth);
                    let settings = settings.clone();
                    Box::pin(async move {
                        use litellm_ports::settings::{AssetKind, SettingsRepo};
                        let ui = settings
                            .get("ui-settings", None, None)
                            .await
                            .map_err(|_| ())?
                            .and_then(|row| {
                                serde_json::from_value::<
                                        litellm_domain::admin::settings::UiSettings,
                                    >(row.value)
                                    .ok()
                            });
                        let hub = settings
                            .get("hub", None, None)
                            .await
                            .map_err(|_| ())?
                            .and_then(|row| {
                                serde_json::from_value::<
                                        litellm_domain::admin::settings::HubSettings,
                                    >(row.value)
                                    .ok()
                            });
                        Ok(litellm_api_http::ui_config::UiConfigView {
                            theme: ui.as_ref().and_then(|u| u.theme.clone()),
                            banner: ui.as_ref().and_then(|u| u.banner.clone()),
                            has_logo: settings
                                .asset(AssetKind::Logo)
                                .await
                                .map_err(|_| ())?
                                .is_some(),
                            has_favicon: false,
                            nav_visibility: ui
                                .as_ref()
                                .map(|u| u.nav_visibility.clone())
                                .unwrap_or_default(),
                            page_access: ui
                                .as_ref()
                                .map(|u| u.page_access.clone())
                                .unwrap_or_default(),
                            default_language: "en".to_owned(),
                            providers: sso
                                .login_providers()
                                .into_iter()
                                .map(|p| litellm_api_http::ui_config::LoginProviderView {
                                    id: p.id.to_string(),
                                    name: p.name,
                                    kind: p.kind.name().to_owned(),
                                })
                                .collect(),
                            bootstrap_initialized: auth.bootstrap_state().await.map_err(|_| ())?
                                == litellm_ports::auth::BootstrapState::Initialized,
                            public_catalog: hub.is_some_and(|h| h.public_catalog),
                            data_plane_base_url: String::new(),
                        })
                    })
                        as futures_util::future::BoxFuture<'static, Result<_, ()>>
                },
            )))
        };
        use litellm_api_http::admin as routes;
        let tenancy_of = || {
            litellm_app::admin::tenancy::Tenancy::new(
                PgTenancyRepo::new(&base.pools),
                UlidGen,
                base.license.clone(),
            )
        };
        let tenancy_admin = Arc::new(litellm_app::admin::tenancy::TenancyAdmin::new(
            tenancy_of(),
            litellm_infra_postgres::admin_tenancy::PgTenancyAdminRepo::new(&base.pools),
            gate(),
        ));
        let team_routes = routes::teams::router(
            admin_auth.clone(),
            Arc::clone(&tenancy_admin),
            public_edge.clone(),
        )
        .merge(routes::organizations::router(
            admin_auth.clone(),
            Arc::clone(&tenancy_admin),
            public_edge.clone(),
        ))
        .merge(routes::projects::router(
            admin_auth.clone(),
            Arc::clone(&tenancy_admin),
            public_edge.clone(),
        ))
        .merge(routes::members::router(
            admin_auth.clone(),
            tenancy_admin,
            public_edge.clone(),
        ))
        .merge(routes::users::router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::users::UserAdmin::new(
                tenancy_of(),
                litellm_infra_postgres::admin_users::PgUserAdminRepo::new(&base.pools),
                litellm_infra_postgres::admin_users::PgServiceAccountTagRepo::new(&base.pools),
                3,
            )),
            Arc::new(litellm_app::admin::end_user_admin::EndUserAdmin::new(
                tenancy_of(),
                litellm_infra_postgres::admin_users::PgEndUserAdminRepo::new(&base.pools),
                litellm_infra_postgres::end_users::PgEndUserRepo::new(
                    &base.pools,
                    Arc::new(UlidGen),
                ),
            )),
            public_edge.clone(),
        ))
        .merge(routes::tenant_objects::router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::limits::LimitTemplateAdmin::new(
                tenancy_of(),
                litellm_infra_postgres::admin_limits::PgLimitTemplateRepo::new(&base.pools),
            )),
            Arc::new(litellm_app::admin::grants::GrantAdmin::new(
                tenancy_of(),
                litellm_infra_postgres::admin_grants::PgGrantAdminRepo::new(&base.pools),
            )),
            public_edge.clone(),
        ))
        .merge(routes::tenant_objects::roles_router(
            admin_auth.clone(),
            public_edge.clone(),
        ));
        let audit_routes = litellm_api_http::admin::audit::router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::audit::AuditAdmin::new(
                litellm_infra_postgres::admin_audit::PgAuditReadRepo::new(&base.pools),
            )),
            public_edge.clone(),
        );
        let spend_routes = litellm_api_http::admin::spend::router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::spend::SpendAdmin::new(
                litellm_infra_postgres::spend_admin::PgSpendReadRepo::new(&base.pools),
                PgTenancyRepo::new(&base.pools),
            )),
            public_edge.clone(),
        )
        .merge(litellm_api_http::admin::exports::router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::exports::ExportAdmin::new(
                litellm_infra_postgres::spend_exports::PgSpendExports::new(&base.pools),
                UlidGen,
            )),
            public_edge.clone(),
        ))
        .merge(litellm_api_http::admin::billing_ops::router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::billing_ops::BillingOpsAdmin::new(
                litellm_infra_postgres::billing_ops::PgBillingOpsRepo::new(&base.pools),
                litellm_app::billing::ManualResolution::new(
                    litellm_infra_postgres::billing::PgBillingRepo::new(
                        &base.pools,
                        litellm_infra_postgres::billing::BillingConfig {
                            lease_ttl: Duration::from_secs(600),
                            accrual_lookback_days: 7,
                        },
                        Arc::new(UlidGen),
                    ),
                    litellm_domain::ids::InstanceId::new(Ulid::new()),
                ),
                PgIdempotencyRepo::new(&base.pools),
                UlidGen,
                litellm_util::redaction::SecretRedactor::new(16).unwrap(),
                Arc::new(litellm_app::billing::HeartbeatWorkerCheck::new(
                    litellm_infra_postgres::instances::PgInstanceRegistry::new(&base.pools),
                    litellm_app::SystemClock,
                    Duration::from_secs(600),
                )),
            )),
            public_edge.clone(),
        ));

        let me_routes = litellm_api_http::admin::me::profile_router(
            admin_auth.clone(),
            Arc::new(litellm_app::admin::me::MeService::new(
                PgTenancyRepo::new(&base.pools),
                Arc::clone(&license_flows),
            )),
            public_edge.clone(),
        );
        let ops_routes = super::admin_ops::routes(
            &base,
            snapshot.clone(),
            admin_auth.clone(),
            public_edge.clone(),
        );
        let models_routes =
            super::admin_models::routes(&base, admin_auth.clone(), public_edge.clone());
        let health_routes = super::admin_models::legacy_routes::health_routes(
            &base,
            admin_auth.clone(),
            public_edge.clone(),
        );
        let pricing_routes = super::admin_pricing::routes(
            &base,
            admin_auth.clone(),
            public_edge.clone(),
            remote.as_ref(),
        );
        let passthrough_routes =
            super::admin_passthrough::routes(&base, admin_auth.clone(), public_edge.clone());
        let workflow_routes = litellm_api_http::admin::workflows::router(
            admin_auth.clone(),
            Arc::new(litellm_app::platform::workflows::WorkflowService::new(
                litellm_infra_postgres::workflows::PgWorkflowRepo::new(&base.pools),
                UlidGen,
            )),
            public_edge.clone(),
        );
        let compliance_routes = litellm_api_http::admin::compliance::router(
            admin_auth.clone(),
            Arc::new(litellm_app::platform::compliance::ComplianceAdmin::new(
                litellm_app::admin::spend::SpendAdmin::new(
                    litellm_infra_postgres::spend_admin::PgSpendReadRepo::new(&base.pools),
                    PgTenancyRepo::new(&base.pools),
                ),
                litellm_infra_postgres::compliance::PgComplianceRepo::new(&base.pools),
            )),
            public_edge.clone(),
        );
        let (plugin_routes, plugins) = super::admin_ui_plugins::routes(
            &base,
            admin_auth.clone(),
            public_edge.clone(),
            Arc::clone(&api),
        );
        let routing_subscription_routes = super::admin_routing_subscriptions::routes(
            &base,
            admin_auth.clone(),
            public_edge.clone(),
        );
        let beta_header_routes = super::admin_branch_dependent_routes::beta_header_routes(
            &base,
            admin_auth.clone(),
            public_edge.clone(),
            remote.as_ref(),
        );
        let provider_budget_routes = super::admin_provider_budget_routes::routes(
            &base,
            admin_auth.clone(),
            public_edge.clone(),
        );
        let (integration_routes, webhook) = crate::api_http::integrations::routes(
            &base.pools,
            Arc::new(gate()),
            admin_auth.clone(),
        )
        .await;
        let signing = crate::http_mcp::admin_servers::SampleSigning::new(
            &base,
            litellm_ports::secrets::KekId(super::admin_models::KEK.to_owned()),
        );
        let sandbox_runner = super::admin_mcp_stdio::FakeRunner::default();
        let app = admin_router(state)
            .merge(workflow_routes)
            .merge(compliance_routes)
            .merge(me_routes)
            .merge(ops_routes)
            .merge(playground_router(
                admin_auth.clone(),
                Arc::clone(&playground_keys),
                public_edge.clone(),
            ))
            .merge(litellm_api_http::admin::keys::router(
                admin_auth_for_keys,
                Arc::clone(&playground_keys),
                public_edge.clone(),
            ))
            .merge(settings_routes)
            .merge(request_log_routes)
            .merge(release_check_routes)
            .merge(budget_routes)
            .merge(spend_routes)
            .merge(billing_import_routes)
            .merge(external_log_routes)
            .merge(key_view_routes)
            .merge(team_routes)
            .merge(audit_routes)
            .merge(ui_config_routes)
            .merge(models_routes)
            .merge(health_routes)
            .merge(pricing_routes)
            .merge(passthrough_routes)
            .merge(plugin_routes)
            .merge(routing_subscription_routes)
            .merge(beta_header_routes)
            .merge(provider_budget_routes)
            .merge(super::admin_search_tools::routes(
                &base,
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(super::admin_sandbox::routes(
                &base,
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(super::admin_prompts::routes(
                &base,
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(super::admin_claude_code_plugin_read::routes(
                &base,
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(crate::http_mcp::admin_servers::routes(
                &base,
                admin_auth.clone(),
                public_edge.clone(),
                &signing,
            ))
            .merge(crate::http_mcp::admin_catalog::routes(
                &base,
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(crate::http_mcp::admin::sessions_routes(
                &base,
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(super::admin_mcp_stdio::routes(
                &base,
                admin_auth.clone(),
                public_edge.clone(),
                sandbox_runner.clone(),
            ))
            .merge(crate::api_http::alerting::routes(
                &base.pools,
                Arc::new(gate()),
                admin_auth.clone(),
            ))
            .merge(crate::api_http::guardrails::routes(
                &base.pools,
                gate(),
                admin_auth.clone(),
            ))
            .merge(crate::api_http::guardrail_lists::routes(
                &base.pools,
                admin_auth.clone(),
            ))
            .merge(integration_routes)
            .merge(super::admin_policies::rig_routes(
                &base,
                snapshot.clone(),
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(super::admin_policy_templates::rig_routes(
                &base,
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(super::admin_collab_agents::routes(
                &base,
                snapshot.clone(),
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(super::admin_collab_resources::routes(
                &base,
                snapshot.clone(),
                Arc::clone(&authenticator) as Arc<dyn litellm_app::auth::OwnerSeats>,
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(super::admin_collab_mcp::routes(
                &base,
                snapshot.clone(),
                admin_auth.clone(),
                public_edge.clone(),
            ))
            .merge(public);
        let admin_mcp: super::admin_mcp::Mount = {
            let auth = admin_auth.clone();
            let gate: Arc<dyn litellm_app::license::RuntimeGate> = Arc::new(gate());
            let management = app.clone();
            Arc::new(move |config| {
                litellm_api_http::admin_mcp::router(
                    auth.clone(),
                    Arc::clone(&gate),
                    management.clone(),
                    config,
                )
                .map(|mounted| mounted.merge(management.clone()))
            })
        };
        let app = admin_mcp(super::admin_mcp::config()).unwrap();
        AdminRig {
            admin_mcp,
            base,
            app,
            delivery,
            plugins,
            oauth,
            webhook,
            sandbox_runner,
            signing,
            _remote: remote,
        }
    }

    /// A request carrying the master key, which administers once the gateway is bootstrapped.
    pub(super) fn key(&self, method: Method, uri: &str) -> Req {
        Req::new(method, uri).header("authorization", &format!("Bearer {MASTER}"))
    }

    /// Bootstraps the gateway with the first administrator and returns their id.
    pub(super) async fn bootstrap(&self) -> UserId {
        let resp = self
            .key(Method::POST, "/admin/v1/bootstrap")
            .json(&json!({"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD}))
            .send(&self.app)
            .await;
        assert_eq!(resp.status(), StatusCode::CREATED);
        body_json(resp).await["user_id"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap()
    }

    pub(super) async fn login(&self, email: &str, password: &str) -> Browser {
        let resp = Req::post("/auth/v1/local/login")
            .json(&json!({"email": email, "password": password}))
            .send(&self.app)
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let session = cookie_named(&resp, SESSION_COOKIE);
        let csrf = cookie_named(&resp, "litellm_csrf");
        Browser {
            cookies: format!(
                "{}={}; litellm_csrf={}",
                session.name, session.value, csrf.value
            ),
            csrf: csrf.value,
        }
    }

    pub(super) async fn admin_browser(&self) -> Browser {
        self.login(ADMIN_EMAIL, ADMIN_PASSWORD).await
    }

    /// A signed-in user with `platform_role` (`None` for a plain user) and, when `org_admin`, the
    /// role of the fixture organization's administrator.
    pub(super) async fn browser_with(
        &self,
        email: &str,
        platform_role: Option<Role>,
        org_admin: bool,
    ) -> Browser {
        let base = &self.base;
        let user = base
            .tenancy
            .create_user(
                &base.root,
                NewUser {
                    email: email.to_owned(),
                    platform_role,
                },
            )
            .await
            .unwrap();
        let phc = Argon2Hasher::new()
            .hash(&SecretValue::new(PASSWORD))
            .await
            .unwrap();
        base.logins
            .set_password(&audit(), user, &phc)
            .await
            .unwrap();
        if org_admin {
            base.tenancy
                .add_membership(
                    &base.root,
                    NewMembership {
                        user,
                        org: base.org,
                        team: None,
                        project: None,
                        role: Role::OrgAdmin,
                    },
                )
                .await
                .unwrap();
        }
        self.login(email, PASSWORD).await
    }

    /// A key of a member of the fixture team.
    async fn issue_key(&self) -> ApiKeyId {
        let base = &self.base;
        let owner = base
            .user_with_password("key-owner@example.test", PASSWORD)
            .await;
        base.tenancy
            .add_membership(
                &base.root,
                NewMembership {
                    user: owner,
                    org: base.org,
                    team: Some(base.team),
                    project: None,
                    role: Role::Member,
                },
            )
            .await
            .unwrap();
        let actor = Actor {
            subject: Subject {
                caller: Caller::Session { user: owner },
                grants: vec![RoleGrant {
                    role: Role::Member,
                    scope: RoleScope::Team(base.team),
                }],
            },
            audit_id: owner.to_string(),
        };
        let keys = Keys::new(
            KeyStores {
                repo: PgKeyRepo::new(&base.pools),
                idempotency: PgIdempotencyRepo::new(&base.pools),
                tenancy: PgTenancyRepo::new(&base.pools),
            },
            OsSecretRng,
            SystemClock,
            UlidGen,
            RotationPolicy::default(),
            Gate::new(
                base.license.clone(),
                PgLicenseRepo::new(&base.pools, Arc::new(UlidGen)),
                UlidGen,
                Arc::new(GateCounters::default()),
            ),
        );
        let request = KeyRequest {
            team: base.team,
            project: None,
            owner: OwnerRef::User(owner),
            name: "ci".to_owned(),
            scopes: BTreeSet::from([KeyScope::Inference]),
            allowed_models: Vec::new(),
            allowed_prompts: Vec::new(),
            allowed_search_tools: Vec::new(),
            policies: Vec::new(),
            allowed_tags: Vec::new(),
            default_tags: Vec::new(),
            limit_policy: None,
            expires_at: None,
            rotation_interval: None,
            allowed_cidrs: None,
            allowed_routes: None,
            allowed_cache_controls: None,
        };
        keys.create(
            &actor,
            request,
            "key-for-mapping",
            &json!({"name": "ci", "scopes": ["inference"]}),
        )
        .await
        .unwrap()
        .key
    }
}

fn idem() -> String {
    Ulid::new().to_string()
}

pub(super) fn code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap()
}

fn oidc_body(name: &str) -> Value {
    json!({
        "name": name, "kind": "oidc", "max_role": "org_admin",
        "config": {
            "template": "generic", "issuer": "https://idp.example.test", "client_id": "cid",
            "scopes": ["openid", "email"], "email_trust": "verified_claim",
        },
    })
}

#[tokio::test]
async fn bootstrap_then_login_then_manage() {
    bounded(async {
        let rig = AdminRig::new("admin_bootstrap_flow").await;

        let anonymous = Req::post("/admin/v1/bootstrap")
            .json(&json!({"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD}))
            .send(&rig.app)
            .await;
        assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
        let wrong = Req::post("/admin/v1/bootstrap")
            .header(
                "authorization",
                "Bearer not-the-master-key-0000000000000000",
            )
            .json(&json!({"email": ADMIN_EMAIL, "password": ADMIN_PASSWORD}))
            .send(&rig.app)
            .await;
        assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);

        let admin = rig.bootstrap().await;
        let again = rig
            .key(Method::POST, "/admin/v1/bootstrap")
            .json(&json!({"email": "second@example.test", "password": ADMIN_PASSWORD}))
            .send(&rig.app)
            .await;
        assert_eq!(again.status(), StatusCode::CONFLICT);
        assert_eq!(code(&body_json(again).await), "already_initialized");

        let browser = rig.admin_browser().await;
        let me = body_json(browser.get("/admin/v1/me").send(&rig.app).await).await;
        assert_eq!(me["caller"], json!("session"));
        assert_eq!(me["user_id"], json!(admin.to_string()));
        assert!(me["grants"].as_array().unwrap().iter().any(|g| g["role"]
            == json!("platform_admin")
            && g["scope"]["type"] == json!("platform")));

        let created = browser
            .write(Method::POST, "/admin/v1/identity-providers")
            .header("idempotency-key", &idem())
            .json(&oidc_body("corporate"))
            .send(&rig.app)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let id = body_json(created).await["id"].as_str().unwrap().to_owned();

        let listed = body_json(
            browser
                .get("/admin/v1/identity-providers")
                .send(&rig.app)
                .await,
        )
        .await;
        let ids: Vec<&str> = listed["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec![id.as_str()]);
        assert_eq!(listed["items"][0]["kind"], json!("oidc"));
        assert_eq!(listed["next_cursor"], Value::Null);
    })
    .await;
}

#[tokio::test]
async fn csrf_required_for_cookie_writes_only() {
    bounded(async {
        let rig = AdminRig::new("admin_csrf").await;
        rig.bootstrap().await;
        let browser = rig.admin_browser().await;

        let no_csrf = Req::post("/admin/v1/identity-providers")
            .cookie(&browser.cookies)
            .header("idempotency-key", &idem())
            .json(&oidc_body("without-csrf"))
            .send(&rig.app)
            .await;
        assert_eq!(no_csrf.status(), StatusCode::FORBIDDEN);
        assert_eq!(code(&body_json(no_csrf).await), "csrf_failed");

        let wrong_csrf = Req::post("/admin/v1/identity-providers")
            .cookie(&browser.cookies)
            .header("x-csrf-token", "not-the-token")
            .header("idempotency-key", &idem())
            .json(&oidc_body("wrong-csrf"))
            .send(&rig.app)
            .await;
        assert_eq!(wrong_csrf.status(), StatusCode::FORBIDDEN);

        let with_csrf = browser
            .write(Method::POST, "/admin/v1/identity-providers")
            .header("idempotency-key", &idem())
            .json(&oidc_body("with-csrf"))
            .send(&rig.app)
            .await;
        assert_eq!(with_csrf.status(), StatusCode::CREATED);

        let bearer = rig
            .key(Method::POST, "/admin/v1/identity-providers")
            .header("idempotency-key", &idem())
            .json(&oidc_body("with-key"))
            .send(&rig.app)
            .await;
        assert_eq!(bearer.status(), StatusCode::CREATED);

        let read = browser
            .get("/admin/v1/identity-providers")
            .send(&rig.app)
            .await;
        assert_eq!(read.status(), StatusCode::OK, "reads need no CSRF token");

        let anonymous = Req::get("/admin/v1/identity-providers")
            .send(&rig.app)
            .await;
        assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(code(&body_json(anonymous).await), "unauthenticated");
    })
    .await;
}

#[tokio::test]
async fn scim_token_plaintext_only_once() {
    bounded(async {
        let rig = AdminRig::new("admin_scim_token").await;
        rig.base.grant(&["scim"]).await;
        rig.bootstrap().await;
        let provider = rig
            .key(Method::POST, "/admin/v1/identity-providers")
            .header("idempotency-key", &idem())
            .json(&json!({"name": "directory", "kind": "scim", "config": {}, "max_role": "member"}))
            .send(&rig.app)
            .await;
        assert_eq!(provider.status(), StatusCode::CREATED);
        let provider = body_json(provider).await["id"].as_str().unwrap().to_owned();
        let tokens = format!("/admin/v1/identity-providers/{provider}/scim-tokens");

        let without_key = rig
            .key(Method::POST, &tokens)
            .json(&json!({}))
            .send(&rig.app)
            .await;
        assert_eq!(without_key.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            code(&body_json(without_key).await),
            "idempotency_key_required"
        );

        let key = idem();
        let first = rig
            .key(Method::POST, &tokens)
            .header("idempotency-key", &key)
            .json(&json!({"ttl_seconds": 86_400}))
            .send(&rig.app)
            .await;
        assert_eq!(first.status(), StatusCode::CREATED);
        let first = body_json(first).await;
        let secret = first["token"].as_str().unwrap().to_owned();
        assert!(secret.starts_with("scim-"));

        let replay = rig
            .key(Method::POST, &tokens)
            .header("idempotency-key", &key)
            .json(&json!({"ttl_seconds": 86_400}))
            .send(&rig.app)
            .await;
        assert_eq!(replay.status(), StatusCode::CONFLICT);
        let replay_text = String::from_utf8(body_bytes(replay).await).unwrap();
        let replay: Value = serde_json::from_str(&replay_text).unwrap();
        assert_eq!(code(&replay), "secret_already_issued");
        assert_eq!(replay["error"]["details"]["token_id"], first["id"]);
        assert!(!replay_text.contains(&secret));

        let other_request = rig
            .key(Method::POST, &tokens)
            .header("idempotency-key", &key)
            .json(&json!({"ttl_seconds": 3_600}))
            .send(&rig.app)
            .await;
        assert_eq!(other_request.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            code(&body_json(other_request).await),
            "idempotency_mismatch"
        );

        let listed = rig.key(Method::GET, &tokens).send(&rig.app).await;
        let listed_text = String::from_utf8(body_bytes(listed).await).unwrap();
        let listed: Value = serde_json::from_str(&listed_text).unwrap();
        assert_eq!(listed["items"].as_array().unwrap().len(), 1);
        assert_eq!(listed["items"][0]["id"], first["id"]);
        assert!(!listed_text.contains(&secret));
        assert!(listed["items"][0].get("token").is_none());

        let revoked = rig
            .key(
                Method::DELETE,
                &format!("{tokens}/{}", first["id"].as_str().unwrap()),
            )
            .send(&rig.app)
            .await;
        assert_eq!(revoked.status(), StatusCode::NO_CONTENT);
    })
    .await;
}

#[tokio::test]
async fn version_conflict_is_409() {
    bounded(async {
        let rig = AdminRig::new("admin_version_conflict").await;
        rig.bootstrap().await;
        let created = rig
            .key(Method::POST, "/admin/v1/identity-providers")
            .header("idempotency-key", &idem())
            .json(&oidc_body("versioned"))
            .send(&rig.app)
            .await;
        let id = body_json(created).await["id"].as_str().unwrap().to_owned();
        let uri = format!("/admin/v1/identity-providers/{id}");
        let current = body_json(rig.key(Method::GET, &uri).send(&rig.app).await).await;
        assert_eq!(current["version"], json!(1));

        let missing = rig
            .key(Method::PATCH, &uri)
            .json(&json!({"name": "renamed"}))
            .send(&rig.app)
            .await;
        assert_eq!(missing.status(), StatusCode::PRECONDITION_REQUIRED);

        let renamed = rig
            .key(Method::PATCH, &uri)
            .header("if-match", "\"1\"")
            .json(&json!({"name": "renamed"}))
            .send(&rig.app)
            .await;
        assert_eq!(renamed.status(), StatusCode::OK);
        assert_eq!(body_json(renamed).await["version"], json!(2));

        let stale = rig
            .key(Method::PATCH, &uri)
            .header("if-match", "1")
            .json(&json!({"name": "again"}))
            .send(&rig.app)
            .await;
        assert_eq!(stale.status(), StatusCode::CONFLICT);
        assert_eq!(code(&body_json(stale).await), "version_conflict");

        let unreadable = rig
            .key(Method::PATCH, &uri)
            .header("if-match", "latest")
            .json(&json!({"name": "again"}))
            .send(&rig.app)
            .await;
        assert_eq!(unreadable.status(), StatusCode::BAD_REQUEST);

        let after = body_json(rig.key(Method::GET, &uri).send(&rig.app).await).await;
        assert_eq!(after["name"], json!("renamed"));
    })
    .await;
}

#[tokio::test]
async fn lists_are_paged_by_cursor() {
    bounded(async {
        let rig = AdminRig::new("admin_paging").await;
        rig.bootstrap().await;
        for name in ["a", "b", "c"] {
            let created = rig
                .key(Method::POST, "/admin/v1/identity-providers")
                .header("idempotency-key", &idem())
                .json(&oidc_body(name))
                .send(&rig.app)
                .await;
            assert_eq!(created.status(), StatusCode::CREATED);
        }
        let mut seen = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let uri = match &cursor {
                Some(cursor) => format!("/admin/v1/identity-providers?limit=2&cursor={cursor}"),
                None => "/admin/v1/identity-providers?limit=2".to_owned(),
            };
            let page = body_json(rig.key(Method::GET, &uri).send(&rig.app).await).await;
            let items = page["items"].as_array().unwrap();
            assert!(items.len() <= 2);
            seen.extend(items.iter().map(|p| p["name"].as_str().unwrap().to_owned()));
            match page["next_cursor"].as_str() {
                Some(next) => cursor = Some(next.to_owned()),
                None => break,
            }
        }
        seen.sort();
        assert_eq!(seen, vec!["a", "b", "c"]);

        let bad = rig
            .key(Method::GET, "/admin/v1/identity-providers?limit=0")
            .send(&rig.app)
            .await;
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
    })
    .await;
}

#[tokio::test]
async fn legacy_jwt_mapping_and_sso_settings_parity() {
    bounded(async {
        let rig = AdminRig::new("admin_legacy_parity").await;
        rig.base.grant(&["jwt_auth", "jwt_key_mapping"]).await;
        rig.bootstrap().await;
        let browser = rig.admin_browser().await;
        let key = rig.issue_key().await;

        // /jwt/key/mapping/new
        let provider = browser
            .write(Method::POST, "/admin/v1/identity-providers")
            .header("idempotency-key", &idem())
            .json(&json!({
                "name": "api-jwt", "kind": "jwt", "max_role": "member",
                "config": {
                    "issuer": "https://jwt.example.test", "audience": "api",
                    "jwks_uri": "https://jwt.example.test/jwks",
                },
            }))
            .send(&rig.app)
            .await;
        assert_eq!(provider.status(), StatusCode::CREATED);
        let provider = body_json(provider).await["id"].as_str().unwrap().to_owned();
        let mapping = browser
            .write(Method::POST, "/admin/v1/jwt-key-mappings")
            .header("idempotency-key", &idem())
            .json(&json!({
                "provider_id": provider, "claim_name": "team", "claim_value": "eng",
                "key_id": key.to_string(),
            }))
            .send(&rig.app)
            .await;
        assert_eq!(mapping.status(), StatusCode::CREATED);
        let mapping = body_json(mapping).await["id"].as_str().unwrap().to_owned();

        // /jwt/key/mapping/info and /list
        let list_uri = format!("/admin/v1/jwt-key-mappings?provider_id={provider}");
        let listed = body_json(browser.get(&list_uri).send(&rig.app).await).await;
        assert_eq!(listed["items"].as_array().unwrap().len(), 1);
        assert_eq!(listed["items"][0]["claim_value"], json!("eng"));
        assert_eq!(listed["items"][0]["key_id"], json!(key.to_string()));

        // /jwt/key/mapping/update
        let updated = browser
            .write(Method::PATCH, &format!("/admin/v1/jwt-key-mappings/{mapping}"))
            .header("if-match", "1")
            .json(&json!({"claim_value": "platform"}))
            .send(&rig.app)
            .await;
        assert_eq!(updated.status(), StatusCode::OK);
        assert_eq!(body_json(updated).await["version"], json!(2));
        let listed = body_json(browser.get(&list_uri).send(&rig.app).await).await;
        assert_eq!(listed["items"][0]["claim_value"], json!("platform"));

        // /jwt/key/mapping/delete
        let deleted = browser
            .write(Method::DELETE, &format!("/admin/v1/jwt-key-mappings/{mapping}"))
            .send(&rig.app)
            .await;
        assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
        let listed = body_json(browser.get(&list_uri).send(&rig.app).await).await;
        assert!(listed["items"].as_array().unwrap().is_empty());

        // /get/sso_settings
        let settings = body_json(
            browser
                .get("/admin/v1/platform-settings/auth")
                .send(&rig.app)
                .await,
        )
        .await;
        let version = settings["version"].as_u64().unwrap();
        assert_eq!(settings["settings"]["ip_allowlist"], Value::Null);

        // /add/allowed_ip
        let added = browser
            .write(Method::PATCH, "/admin/v1/platform-settings/auth")
            .header("if-match", &version.to_string())
            .json(&json!({"ip_allowlist": ["203.0.113.0/24"]}))
            .send(&rig.app)
            .await;
        assert_eq!(added.status(), StatusCode::OK);
        let version = body_json(added).await["version"].as_u64().unwrap();
        assert_eq!(version, settings["version"].as_u64().unwrap() + 1);

        // /get/allowed_ips
        let settings = body_json(
            browser
                .get("/admin/v1/platform-settings/auth")
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(settings["settings"]["ip_allowlist"], json!(["203.0.113.0/24"]));

        // /update/sso_settings
        let throttled = browser
            .write(Method::PATCH, "/admin/v1/platform-settings/auth")
            .header("if-match", &version.to_string())
            .json(&json!({"login_throttle": {"max_failures": 7}}))
            .send(&rig.app)
            .await;
        assert_eq!(throttled.status(), StatusCode::OK);
        let version = body_json(throttled).await["version"].as_u64().unwrap();

        // /delete/allowed_ip
        let removed = browser
            .write(Method::PATCH, "/admin/v1/platform-settings/auth")
            .header("if-match", &version.to_string())
            .json(&json!({"ip_allowlist": null}))
            .send(&rig.app)
            .await;
        assert_eq!(removed.status(), StatusCode::OK);
        let settings = body_json(
            browser
                .get("/admin/v1/platform-settings/auth")
                .send(&rig.app)
                .await,
        )
        .await;
        assert_eq!(settings["settings"]["ip_allowlist"], Value::Null);
        assert_eq!(settings["settings"]["login_throttle"]["max_failures"], json!(7));

        // /user/password/change
        let wrong = browser
            .write(Method::POST, "/admin/v1/me/password")
            .json(&json!({"current_password": "not the password", "new_password": "a brand new passphrase"}))
            .send(&rig.app)
            .await;
        assert_eq!(wrong.status(), StatusCode::FORBIDDEN);
        assert_eq!(code(&body_json(wrong).await), "invalid_credentials");
        let changed = browser
            .write(Method::POST, "/admin/v1/me/password")
            .json(&json!({"current_password": ADMIN_PASSWORD, "new_password": "a brand new passphrase"}))
            .send(&rig.app)
            .await;
        assert_eq!(changed.status(), StatusCode::OK);
        assert!(!cookie_named(&changed, SESSION_COOKIE).value.is_empty());
        let old_session = browser.get("/admin/v1/me").send(&rig.app).await;
        assert_eq!(
            old_session.status(),
            StatusCode::UNAUTHORIZED,
            "a password change ends every earlier session"
        );
        let again = rig.login(ADMIN_EMAIL, "a brand new passphrase").await;

        // /session/logout and the session list
        let sessions = body_json(again.get("/admin/v1/sessions").send(&rig.app).await).await;
        let live = sessions["items"].as_array().unwrap();
        assert!(live.len() >= 2, "the session the change issued and the new login");
        for session in live {
            let revoked = rig
                .key(
                    Method::DELETE,
                    &format!("/admin/v1/sessions/{}", session["id"].as_str().unwrap()),
                )
                .send(&rig.app)
                .await;
            assert_eq!(revoked.status(), StatusCode::NO_CONTENT);
        }
        let gone = again.get("/admin/v1/me").send(&rig.app).await;
        assert_eq!(gone.status(), StatusCode::UNAUTHORIZED);

        let third = rig.login(ADMIN_EMAIL, "a brand new passphrase").await;
        let logout = third
            .write(Method::POST, "/auth/v1/logout")
            .send(&rig.app)
            .await;
        assert_eq!(logout.status(), StatusCode::OK);
        let after_logout = third.get("/admin/v1/me").send(&rig.app).await;
        assert_eq!(after_logout.status(), StatusCode::UNAUTHORIZED);

        // /sso/readiness
        let idp = super::admin_diagnostics::debug_idp().await;
        let oidc = super::admin_diagnostics::add_oidc(&rig, &idp).await;
        let readiness = rig
            .key(
                Method::POST,
                &format!("/admin/v1/identity-providers/{oidc}/test"),
            )
            .send(&rig.app)
            .await;
        assert_eq!(readiness.status(), StatusCode::OK);
        let readiness = body_json(readiness).await;
        let checks = readiness["checks"].as_array().unwrap();
        assert_eq!(checks.len(), 2);
        assert!(checks.iter().all(|check| check["status"] == json!("ok")));

        // /sso/debug/login and /sso/debug/callback
        let user = crate::support::fake_idp::FakeUser::new(
            "debug-subject-1",
            "dana@corp.example.test",
        );
        let callback =
            super::admin_diagnostics::debug_round_trip(&rig, &idp, oidc, &user).await;
        assert_eq!(callback.status(), StatusCode::OK);
        let shown = body_json(callback).await;
        assert_eq!(shown["claims"]["email"], json!("***@corp.example.test"));
    })
    .await;
}

#[tokio::test]
async fn authorization_reads_rows_and_enforces_the_role_ceiling() {
    bounded(async {
        let rig = AdminRig::new("admin_authz_rows").await;
        rig.bootstrap().await;
        let base = &rig.base;
        let platform = rig
            .key(Method::POST, "/admin/v1/identity-providers")
            .header("idempotency-key", &idem())
            .json(&oidc_body("platform-sso"))
            .send(&rig.app)
            .await;
        let platform = body_json(platform).await["id"].as_str().unwrap().to_owned();
        let other_org = base
            .tenancy
            .create_org(
                &base.root,
                NewOrg {
                    name: "other".to_owned(),
                },
            )
            .await
            .unwrap();

        let org_admin = base
            .user_with_password("org-admin@example.test", PASSWORD)
            .await;
        base.tenancy
            .add_membership(
                &base.root,
                NewMembership {
                    user: org_admin,
                    org: base.org,
                    team: None,
                    project: None,
                    role: Role::OrgAdmin,
                },
            )
            .await
            .unwrap();
        let org_admin = rig.login("org-admin@example.test", PASSWORD).await;

        let foreign_org = org_admin
            .write(Method::POST, "/admin/v1/identity-providers")
            .header("idempotency-key", &idem())
            .json(&json!({
                "owner_org": other_org.to_string(), "name": "foreign", "kind": "oidc",
                "max_role": "member",
                "config": {
                    "template": "generic", "issuer": "https://idp.example.test",
                    "client_id": "cid", "scopes": ["openid"], "email_trust": "verified_claim",
                },
            }))
            .send(&rig.app)
            .await;
        assert_eq!(foreign_org.status(), StatusCode::FORBIDDEN);

        let platform_row = org_admin
            .write(
                Method::PATCH,
                &format!("/admin/v1/identity-providers/{platform}"),
            )
            .header("if-match", "1")
            .json(&json!({"enabled": false}))
            .send(&rig.app)
            .await;
        assert_eq!(
            platform_row.status(),
            StatusCode::FORBIDDEN,
            "the provider's own row says it is platform-level, whatever the caller names"
        );
        let mapping = org_admin
            .write(
                Method::POST,
                &format!("/admin/v1/identity-providers/{platform}/role-mappings"),
            )
            .header("idempotency-key", &idem())
            .json(&json!({
                "match": {"type": "group", "value": "admins"},
                "target": {"scope": "platform", "role": "platform_admin"},
                "confirm_platform_role": true,
            }))
            .send(&rig.app)
            .await;
        assert_eq!(mapping.status(), StatusCode::FORBIDDEN);

        let team_admin = base
            .user_with_password("team-admin@example.test", PASSWORD)
            .await;
        base.tenancy
            .add_membership(
                &base.root,
                NewMembership {
                    user: team_admin,
                    org: base.org,
                    team: Some(base.team),
                    project: None,
                    role: Role::TeamAdmin,
                },
            )
            .await
            .unwrap();
        let team_admin = rig.login("team-admin@example.test", PASSWORD).await;
        let above = team_admin
            .write(Method::POST, "/admin/v1/invitations")
            .json(&json!({
                "org_id": base.org.to_string(), "team_id": base.team.to_string(),
                "email": "promoted@example.test", "role": "org_admin",
            }))
            .send(&rig.app)
            .await;
        assert_eq!(
            above.status(),
            StatusCode::FORBIDDEN,
            "a role above the inviter's own"
        );
        let within = team_admin
            .write(Method::POST, "/admin/v1/invitations")
            .json(&json!({
                "org_id": base.org.to_string(), "team_id": base.team.to_string(),
                "email": "teammate@example.test", "role": "member",
            }))
            .send(&rig.app)
            .await;
        assert_eq!(within.status(), StatusCode::CREATED);
        let elsewhere = team_admin
            .write(Method::POST, "/admin/v1/invitations")
            .json(&json!({
                "org_id": other_org.to_string(), "email": "stranger@example.test",
                "role": "member",
            }))
            .send(&rig.app)
            .await;
        assert_eq!(elsewhere.status(), StatusCode::FORBIDDEN);
    })
    .await;
}

/// Platform viewers read every provider and write none. Roles by (read, write) on an
/// organization-owned provider: platform_admin (yes, yes), platform_viewer (yes, no), org_admin of
/// the owning org (yes, yes), every other role (no, no).
#[tokio::test]
async fn a_read_only_role_cannot_update_an_org_identity_provider() {
    bounded(async {
        let rig = AdminRig::new("admin_read_only_provider").await;
        rig.base.grant(&["org_idp"]).await;
        rig.bootstrap().await;
        let base = &rig.base;
        let created = rig
            .key(Method::POST, "/admin/v1/identity-providers")
            .header("idempotency-key", &idem())
            .json(&json!({
                "owner_org": base.org.to_string(), "name": "org-sso", "kind": "oidc",
                "max_role": "member",
                "config": {
                    "template": "generic", "issuer": "https://idp.example.test",
                    "client_id": "cid", "scopes": ["openid", "email"],
                    "email_trust": "verified_claim",
                },
            }))
            .send(&rig.app)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let id = body_json(created).await["id"].as_str().unwrap().to_owned();
        let uri = format!("/admin/v1/identity-providers/{id}");

        let viewer = base
            .tenancy
            .create_user(
                &base.root,
                NewUser {
                    email: "viewer@example.test".to_owned(),
                    platform_role: Some(Role::PlatformViewer),
                },
            )
            .await
            .unwrap();
        let phc = Argon2Hasher::new()
            .hash(&SecretValue::new(PASSWORD))
            .await
            .unwrap();
        base.logins
            .set_password(&audit(), viewer, &phc)
            .await
            .unwrap();
        let viewer = rig.login("viewer@example.test", PASSWORD).await;

        let read = viewer.get(&uri).send(&rig.app).await;
        assert_eq!(
            read.status(),
            StatusCode::OK,
            "the viewer reads the provider"
        );
        let update = viewer
            .write(Method::PATCH, &uri)
            .header("if-match", "1")
            .json(&json!({"name": "hijacked"}))
            .send(&rig.app)
            .await;
        assert_eq!(update.status(), StatusCode::FORBIDDEN);
        let delete = viewer.write(Method::DELETE, &uri).send(&rig.app).await;
        assert_eq!(delete.status(), StatusCode::FORBIDDEN);
        let mapping = viewer
            .write(Method::POST, &format!("{uri}/role-mappings"))
            .header("idempotency-key", &idem())
            .json(&json!({
                "match": {"type": "group", "value": "g"},
                "target": {"scope": "org", "org_id": base.org.to_string(), "role": "member"},
            }))
            .send(&rig.app)
            .await;
        assert_eq!(mapping.status(), StatusCode::FORBIDDEN);

        let org_admin = base
            .user_with_password("owner-admin@example.test", PASSWORD)
            .await;
        base.tenancy
            .add_membership(
                &base.root,
                NewMembership {
                    user: org_admin,
                    org: base.org,
                    team: None,
                    project: None,
                    role: Role::OrgAdmin,
                },
            )
            .await
            .unwrap();
        let org_admin = rig.login("owner-admin@example.test", PASSWORD).await;
        let by_org_admin = org_admin
            .write(Method::PATCH, &uri)
            .header("if-match", "1")
            .json(&json!({"name": "renamed-by-org-admin"}))
            .send(&rig.app)
            .await;
        assert_eq!(by_org_admin.status(), StatusCode::OK);
        let by_platform_admin = rig
            .key(Method::PATCH, &uri)
            .header("if-match", "2")
            .json(&json!({"name": "renamed-by-platform-admin"}))
            .send(&rig.app)
            .await;
        assert_eq!(by_platform_admin.status(), StatusCode::OK);
        let after = body_json(rig.key(Method::GET, &uri).send(&rig.app).await).await;
        assert_eq!(after["name"], json!("renamed-by-platform-admin"));
    })
    .await;
}

#[tokio::test]
async fn mappings_settings_policy_guard_domains_and_links_are_served_through_the_admin_api() {
    bounded(async {
        let rig = AdminRig::new("admin_api_surface").await;
        rig.bootstrap().await;
        let browser = rig.admin_browser().await;
        let (org, team) = (rig.base.org, rig.base.team);

        let created = browser
            .write(Method::POST, "/admin/v1/identity-providers")
            .header("idempotency-key", &idem())
            .json(&oidc_body("surface"))
            .send(&rig.app)
            .await;
        assert_eq!(created.status(), StatusCode::CREATED);
        let provider = body_json(created).await["id"].as_str().unwrap().to_owned();

        let mappings = format!("/admin/v1/identity-providers/{provider}/role-mappings");
        let made = browser
            .write(Method::POST, &mappings)
            .header("idempotency-key", &idem())
            .json(&json!({
                "match": {"type": "group", "value": "admins"},
                "target": {"scope": "team", "team_id": team.to_string(), "role": "member"},
            }))
            .send(&rig.app)
            .await;
        assert_eq!(made.status(), StatusCode::CREATED);
        let mapping = body_json(made).await["id"].as_str().unwrap().to_owned();
        let listed = body_json(browser.get(&mappings).send(&rig.app).await).await;
        assert_eq!(listed["items"][0]["id"], json!(mapping));
        let removed = browser
            .write(Method::DELETE, &format!("{mappings}/{mapping}"))
            .send(&rig.app)
            .await;
        assert_eq!(removed.status(), StatusCode::NO_CONTENT);
        let listed = body_json(browser.get(&mappings).send(&rig.app).await).await;
        assert_eq!(listed["items"], json!([]));

        let settings = body_json(
            browser
                .get("/admin/v1/platform-settings/auth")
                .send(&rig.app)
                .await,
        )
        .await;
        let patched = browser
            .write(Method::PATCH, "/admin/v1/platform-settings/auth")
            .header("if-match", &settings["version"].to_string())
            .json(&settings["settings"])
            .send(&rig.app)
            .await;
        assert_eq!(patched.status(), StatusCode::OK);
        assert_eq!(
            body_json(patched).await["version"].as_u64(),
            Some(settings["version"].as_u64().unwrap() + 1)
        );

        let policy_uri = format!("/admin/v1/organizations/{org}/auth-policy");
        let policy = body_json(browser.get(&policy_uri).send(&rig.app).await).await;
        let put = browser
            .write(Method::PUT, &policy_uri)
            .json(&json!({"sso_enforced": false, "allowed_providers": []}))
            .send(&rig.app)
            .await;
        assert_eq!(put.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            body_json(browser.get(&policy_uri).send(&rig.app).await).await,
            policy
        );

        let scim = IdentityProviderId::new(Ulid::new());
        rig.base
            .provider(scim, None, ProviderKind::Scim, json!({}))
            .await;
        let guard = format!("/admin/v1/identity-providers/{scim}/scim-guard");
        assert_eq!(browser.get(&guard).send(&rig.app).await.status(), StatusCode::OK);
        let reset = browser
            .write(Method::POST, &format!("{guard}/reset"))
            .send(&rig.app)
            .await;
        assert_eq!(reset.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            body_json(browser.get(&guard).send(&rig.app).await).await["tripped_at"],
            Value::Null
        );

        let domains = "/admin/v1/org-email-domains";
        let claimed = browser
            .write(Method::POST, domains)
            .json(&json!({"org_id": org.to_string(), "domain": "surface.example"}))
            .send(&rig.app)
            .await;
        assert_eq!(claimed.status(), StatusCode::CREATED);
        let claim = body_json(claimed).await["id"].as_str().unwrap().to_owned();
        let listed = body_json(browser.get(domains).send(&rig.app).await).await;
        assert_eq!(listed["items"][0]["status"], json!("pending"));
        let verified = browser
            .write(Method::POST, &format!("{domains}/{claim}/verify"))
            .send(&rig.app)
            .await;
        assert_eq!(verified.status(), StatusCode::OK);
        assert_eq!(body_json(verified).await["outcome"], json!("unverified"));
        let approved = browser
            .write(Method::POST, &format!("{domains}/{claim}/approve"))
            .send(&rig.app)
            .await;
        assert_eq!(approved.status(), StatusCode::NO_CONTENT);
        let listed = body_json(browser.get(domains).send(&rig.app).await).await;
        assert_eq!(listed["items"][0]["status"], json!("verified"));
        let revoked = browser
            .write(Method::POST, &format!("{domains}/{claim}/revoke"))
            .send(&rig.app)
            .await;
        assert_eq!(revoked.status(), StatusCode::NO_CONTENT);
        let listed = body_json(browser.get(domains).send(&rig.app).await).await;
        assert_eq!(listed["items"][0]["status"], json!("revoked"));

        let links = body_json(browser.get("/admin/v1/user-identities").send(&rig.app).await).await;
        assert_eq!(links["items"], json!([]));
        let unlinked = browser
            .write(
                Method::DELETE,
                &format!("/admin/v1/user-identities/{}", Ulid::new()),
            )
            .send(&rig.app)
            .await;
        assert_eq!(unlinked.status(), StatusCode::NOT_FOUND);
        let merged = browser
            .write(Method::POST, "/admin/v1/user-identities/merge")
            .json(&json!({"from_user": Ulid::new().to_string(), "into_user": Ulid::new().to_string()}))
            .send(&rig.app)
            .await;
        assert_eq!(merged.status(), StatusCode::NOT_FOUND);
    })
    .await;
}

/// Seals request log bodies with a reversible mask, so the tests can read stored bodies back
/// through the API without a key hierarchy.
pub(super) struct RequestLogMask;

impl litellm_ports::blob::ChunkSealer for RequestLogMask {
    fn seal<'a>(
        &'a self,
        _: litellm_domain::ids::TeamId,
        _: &'a [u8],
        plain: &'a [u8],
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>>
    {
        Box::pin(std::future::ready(Ok(plain
            .iter()
            .map(|b| b ^ 0x5a)
            .collect())))
    }

    fn open<'a>(
        &'a self,
        _: litellm_domain::ids::TeamId,
        _: &'a [u8],
        sealed: &'a [u8],
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<u8>, litellm_ports::blob::SealFailure>>
    {
        Box::pin(std::future::ready(Ok(sealed
            .iter()
            .map(|b| b ^ 0x5a)
            .collect())))
    }
}
