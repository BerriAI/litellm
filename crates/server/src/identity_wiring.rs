//! The identity and license half of the composition root (plan Task 31; design §8.12, §8.16,
//! §8.17.6, §8.21): the license evaluation and its loop, the identity directory, the API
//! authentication chain shared by the inference pipeline and the management API, the leader-elected
//! jobs and the public and management routes (admin and all roles).

use std::sync::Arc;

use axum::Router;
use futures_util::future::BoxFuture;
use litellm_api_http::admin::extract::AdminAuth;
use litellm_api_http::admin::{self, AdminState, InvitationCreation};
use litellm_api_http::auth_v1::{self, AuthV1State};
use litellm_api_http::inference::AuthHeaderNames;
use litellm_api_http::onboarding::{self, OnboardingState};
use litellm_api_http::scim::{self, ScimState};
use litellm_api_http::session::PublicEdge;
use litellm_api_http::ui_config::{FnUiConfig, LoginProviderView, UiConfigView};
use litellm_app::admin::audit::AuditAdmin;
use litellm_app::admin::billing_import::BillingImport;
use litellm_app::admin::billing_ops::BillingOpsAdmin;
use litellm_app::admin::budgets::BudgetAdmin;
use litellm_app::admin::end_user_admin::EndUserAdmin;
use litellm_app::admin::exports::ExportAdmin;
use litellm_app::admin::grants::GrantAdmin;
use litellm_app::admin::key_views::KeyViews;
use litellm_app::admin::keys::{KeyStores, Keys};
use litellm_app::admin::limits::LimitTemplateAdmin;
use litellm_app::admin::me::MeService;
use litellm_app::admin::settings::SettingsAdmin;
use litellm_app::admin::spend::SpendAdmin;
use litellm_app::admin::tenancy::{Tenancy, TenancyAdmin};
use litellm_app::admin::throttle::{AdminRateGate, AdminThrottle, AdminThrottleConfig};
use litellm_app::admin::users::UserAdmin;
use litellm_app::agents::identity::ManagedIdentityVerifier;
use litellm_app::agents::managed_auth::ManagedAuth;
use litellm_app::auth::bootstrap::Bootstrapper;
use litellm_app::billing::{HeartbeatWorkerCheck, ManualResolution};
use litellm_app::config::SnapshotHandle;
use litellm_app::identity::api_auth::{ApiAuthenticator, IdentityAuth, ProviderSecrets};
use litellm_app::identity::bearer::TokenAuth;
use litellm_app::identity::diagnostics::ProviderDiagnostics;
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::domains::{DomainClaimVerify, EmailDomains, IdentityLinks};
use litellm_app::identity::local::{ConfiguredThrottle, LocalLogin};
use litellm_app::identity::login::LoginOrchestrator;
use litellm_app::identity::onboarding::Onboarding;
use litellm_app::identity::providers::ProviderAdmin;
use litellm_app::identity::scim::{Scim, ScimStores};
use litellm_app::identity::sessions::Sessions;
use litellm_app::identity::sso::Sso;
use litellm_app::jobs::DynJob;
use litellm_app::license::{
    Gate, GateCounters, LicenseApi, LicenseClockTick, LicenseEvaluator, LicenseHandle,
    LicenseService, LicenseStateRecord, LicenseUsageReconcile, LicenseWriter,
};
use litellm_app::oauth::authorize::UserTeams;
use litellm_app::oauth::exchange::IdentityAssertions;
use litellm_app::secrets::CredentialService;
use litellm_app::{OsSecretRng, SystemClock, UlidGen};
use litellm_domain::admin::settings::{HubSettings, UiSettings};
use litellm_domain::ids::InstanceId;
use litellm_infra_http::{HttpClients, TxtResolver, UrlPolicy};
use litellm_infra_identity::saml::BergshamraSamlVerifier;
use litellm_infra_identity::{
    Argon2Hasher, HibpClient, HttpIntrospector, HttpWebhookClient, IntrospectionSettings,
    JwtSettings, JwtVerifier, OidcSettings, OpenIdClient,
};
use litellm_infra_license::{Ed25519Verifier, TrustedKeys};
use litellm_infra_postgres::admin_audit::PgAuditReadRepo;
use litellm_infra_postgres::admin_grants::PgGrantAdminRepo;
use litellm_infra_postgres::admin_keys::PgKeyAdminRepo;
use litellm_infra_postgres::admin_limits::PgLimitTemplateRepo;
use litellm_infra_postgres::admin_tenancy::PgTenancyAdminRepo;
use litellm_infra_postgres::admin_users::{
    PgEndUserAdminRepo, PgServiceAccountTagRepo, PgUserAdminRepo,
};
use litellm_infra_postgres::agent_identities::PgAgentIdentityRepo;
use litellm_infra_postgres::auth::PgPrincipalRepo;
use litellm_infra_postgres::billing::PgBillingRepo;
use litellm_infra_postgres::billing_ops::PgBillingOpsRepo;
use litellm_infra_postgres::budgets::PgBudgetReadRepo;
use litellm_infra_postgres::credentials::PgCredentialRepo;
use litellm_infra_postgres::end_users::PgEndUserRepo;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::identity::{PgDomainRepo, PgIdentityRepo, PgUserIdentityRepo};
use litellm_infra_postgres::instances::PgInstanceRegistry;
use litellm_infra_postgres::invitations::PgInvitationRepo;
use litellm_infra_postgres::kek::PgKekStore;
use litellm_infra_postgres::keys::PgKeyRepo;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_postgres::pools::PgPools;
use litellm_infra_postgres::scim::PgScimRepo;
use litellm_infra_postgres::settings::PgSettingsRepo;
use litellm_infra_postgres::spend_admin::PgSpendReadRepo;
use litellm_infra_postgres::spend_exports::PgSpendExports;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisFlowStore, RedisLimiter, RedisLoginThrottle, RedisSessionStore,
};
use litellm_infra_secrets::{KeyRing, KeyRingSubkeys, Resolver};
use litellm_ports::auth::BootstrapState;
use litellm_ports::identity::SamlVerifier;
use litellm_ports::license::LicenseRepo;
use litellm_ports::secrets::{KekStore, SecretResolver};
use litellm_ports::settings::{AssetKind, SettingsRepo};
use litellm_util::redaction::{DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH, SecretRedactor};
use tokio_util::sync::CancellationToken;
use url::Url;

use crate::config::BootstrapConfig;
use crate::p8_wiring::MailDelivery;
use crate::startup::{Exit, LICENSE_EVALUATION, PgAuthenticator, StartupError, Tasks, fail};

pub(crate) type PgGate = Gate<PgLicenseRepo, UlidGen>;
type Secrets = ProviderSecrets<PgCredentialRepo, Arc<KeyRing>, Arc<Resolver>>;
type Webhooks = HttpWebhookClient<Secrets>;
pub(crate) type PgSessions = Sessions<PgLoginRepo, RedisSessionStore, SystemClock, PgIdentityRepo>;

pub(crate) type PgAdminAuth = AdminAuth<Api, PgSessions>;
type Orchestrator = LoginOrchestrator<
    PgLoginRepo,
    RedisSessionStore,
    SystemClock,
    PgIdentityRepo,
    UlidGen,
    Webhooks,
>;
type Tokens = TokenAuth<
    PgIdentityRepo,
    JwtVerifier,
    HttpIntrospector,
    Orchestrator,
    Secrets,
    PgGate,
    SystemClock,
>;
type External = IdentityAuth<PgIdentityRepo, Webhooks, PgIdentityRepo, SystemClock, UlidGen>;

/// The authentication chain of every API request (§8.21.8): virtual keys, trusted proxy headers,
/// JWT, OAuth2 introspection and the custom webhook, in the fixed order.
pub(crate) type Api = ManagedAuth<
    ApiAuthenticator<PgPrincipalRepo, RedisLimiter, SystemClock, UlidGen, External, Tokens>,
    IdentityDirectory<PgIdentityRepo>,
    JwtVerifier,
    PgAgentIdentityRepo,
>;

/// The headers the authentication methods read, as the identity directory configures them now.
pub(crate) struct DirectoryHeaders(IdentityDirectory<PgIdentityRepo>);

impl AuthHeaderNames for DirectoryHeaders {
    fn identity(&self) -> Vec<String> {
        self.0.identity_header_names()
    }

    fn webhook(&self) -> Vec<String> {
        self.0.webhook_header_names()
    }
}

/// What the identity side is assembled from.
pub(crate) struct IdentityParts<'a> {
    pub(crate) cfg: &'a BootstrapConfig,
    pub(crate) http: &'a HttpClients,
    pub(crate) pools: &'a PgPools,
    pub(crate) keyring: &'a Arc<KeyRing>,
    pub(crate) resolver: &'a Arc<Resolver>,
    pub(crate) snapshot: &'a SnapshotHandle,
    pub(crate) redis: &'a RedisClient,
    pub(crate) keys: &'a KeySpace,
    pub(crate) credentials: &'a Arc<CredentialService<PgCredentialRepo, Arc<KeyRing>>>,
    pub(crate) authenticator: &'a Arc<PgAuthenticator>,
    pub(crate) license: LicenseHandle,
    pub(crate) counters: Arc<GateCounters>,
    /// Told about every completed OIDC login, so a login assertion can be kept for ID-JAG servers.
    pub(crate) login_capture: Option<Arc<dyn litellm_ports::mcp::LoginCaptureSink>>,
    pub(crate) instance: InstanceId,
    /// Told whenever a login session ends by logout, so the grants of that user end with it.
    pub(crate) logout_hook: Arc<dyn litellm_app::identity::sessions::LogoutHook>,
}

/// Everything the identity side contributes to the running gateway.
pub(crate) struct Identity {
    pub(crate) api: Arc<Api>,
    pub(crate) gate: PgGate,
    surfaces: Router,
    admin_auth: PgAdminAuth,
    sessions: Arc<PgSessions>,
    edge: PublicEdge,
    /// The one per client address window of every route of the public catalog.
    public_limiter: Arc<litellm_api_http::mcp::public::IpLimiter>,
    pub(crate) directory: IdentityDirectory<PgIdentityRepo>,
    evaluator: Arc<LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>>,
    service: Arc<LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>>,
    license_repo: PgLicenseRepo,
    license: LicenseHandle,
    subkeys: Arc<KeyRingSubkeys>,
    kek: PgKekStore,
    jwt: JwtVerifier,
    resolver: Arc<Orchestrator>,
}

fn secrets(parts: &IdentityParts<'_>) -> Secrets {
    ProviderSecrets::new(
        Arc::clone(parts.credentials),
        Arc::clone(parts.resolver),
        parts.snapshot.clone(),
    )
}

fn webhooks(parts: &IdentityParts<'_>, policy: &UrlPolicy) -> Webhooks {
    HttpWebhookClient::with_policy(parts.http, policy.clone(), secrets(parts))
}

pub(crate) fn public_base_url(cfg: &BootstrapConfig) -> Result<Url, StartupError> {
    match cfg.server.public_base_url() {
        Some(url) => Ok(url.clone()),
        None => {
            tracing::warn!(
                listen = %cfg.server.listen,
                "public_base_url_unset: sign-in callbacks and links use the listen address"
            );
            Url::parse(&format!("http://127.0.0.1:{}/", cfg.server.listen.port())).map_err(fail(
                LICENSE_EVALUATION,
                Exit::Config,
                "public_base_url_invalid",
            ))
        }
    }
}

/// Builds the identity side; `writer` is the only way an evaluation is published into
/// `parts.license`, and it belongs to the evaluator this builds.
pub(crate) async fn build(
    parts: IdentityParts<'_>,
    writer: LicenseWriter,
    delivery: MailDelivery,
) -> Result<Identity, StartupError> {
    let cfg = parts.cfg;
    let policy = cfg.http.global_url_policy();
    let identity_repo = PgIdentityRepo::new(parts.pools);
    let directory = IdentityDirectory::load(identity_repo.clone())
        .await
        .map_err(fail(LICENSE_EVALUATION, Exit::Dependency, "postgres_error"))?;
    let license_repo = PgLicenseRepo::new(parts.pools, Arc::new(UlidGen));
    let verifier = || Ed25519Verifier::new(TrustedKeys::embedded());
    let gate = Gate::new(
        parts.license.clone(),
        license_repo.clone(),
        UlidGen,
        Arc::clone(&parts.counters),
    );
    let evaluator = Arc::new(LicenseEvaluator::new(
        license_repo.clone(),
        verifier(),
        writer,
    ));
    let service = Arc::new(LicenseService::new(
        license_repo.clone(),
        verifier(),
        parts.license.clone(),
        Arc::clone(&parts.counters),
        UlidGen,
    ));
    let edge = PublicEdge {
        trusted_proxies: cfg.server.trusted_proxies(),
        cookies: cfg.session.cookies(),
    };
    let base_url = public_base_url(cfg)?;
    let sessions = Arc::new(
        Sessions::new(
            Arc::new(PgLoginRepo::new(parts.pools)),
            RedisSessionStore::new(parts.redis.clone(), parts.keys.clone()),
            directory.clone(),
            SystemClock,
            Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(parts.pools)),
        )
        .with_logout_hook(Arc::clone(&parts.logout_hook)),
    );
    let orchestrator = |sessions: &Arc<PgSessions>| {
        LoginOrchestrator::new(
            Arc::clone(sessions),
            parts.license.clone(),
            UlidGen,
            webhooks(&parts, &policy),
        )
    };
    let oidc = OpenIdClient::with_settings(
        parts.http.clone(),
        OidcSettings {
            platform_policy: policy.clone(),
            ..OidcSettings::default()
        },
    );
    let jwt = JwtVerifier::with_settings(
        parts.http.clone(),
        JwtSettings {
            platform_policy: policy.clone(),
            ..JwtSettings::default()
        },
    );
    let introspector = HttpIntrospector::with_settings(
        parts.http.clone(),
        IntrospectionSettings {
            platform_policy: policy.clone(),
            ..IntrospectionSettings::default()
        },
    );
    let chain = ApiAuthenticator::with_external(
        Arc::clone(parts.authenticator),
        IdentityAuth::new(
            directory.clone(),
            webhooks(&parts, &policy),
            identity_repo.clone(),
            SystemClock,
            UlidGen,
        ),
    )
    .with_bearer(TokenAuth::new(
        directory.clone(),
        jwt.clone(),
        introspector.clone(),
        orchestrator(&sessions),
        secrets(&parts),
        gate.clone(),
        SystemClock,
    ));
    // A token whose application is bound to an agent is that agent's identity, never a user's
    // and never an administrator's (§8.23.7).
    let api = Arc::new(ManagedAuth::new(
        chain,
        Arc::new(ManagedIdentityVerifier::new(
            directory.clone(),
            jwt.clone(),
            PgAgentIdentityRepo::new(parts.pools),
        )),
        parts.snapshot.clone(),
    ));
    let saml: Arc<dyn SamlVerifier> = Arc::new(BergshamraSamlVerifier::new());
    let providers = Arc::new(ProviderAdmin::new(
        identity_repo.clone(),
        gate.clone(),
        parts.license.clone(),
        UlidGen,
        Arc::clone(&saml),
    ));
    let flows = || RedisFlowStore::new(parts.redis.clone(), parts.keys.clone());
    let sso = Sso::new(
        Arc::clone(&sessions),
        orchestrator(&sessions),
        flows(),
        oidc.clone(),
        secrets(&parts),
        BergshamraSamlVerifier::new(),
        secrets(&parts),
        parts.license.clone(),
        &base_url,
    )
    .and_then(|sso| sso.with_default_return_to(&cfg.identity.login_return_default))
    .map_err(fail(LICENSE_EVALUATION, Exit::Config, "sso_config_invalid"))?;
    let sso = match &parts.login_capture {
        Some(sink) => sso.with_login_capture(Arc::clone(sink)),
        None => sso,
    }
    .with_verified_subjects(Arc::new(PgAgentIdentityRepo::admin(parts.pools)));
    let local = Arc::new(LocalLogin::new(
        Argon2Hasher::new(),
        HibpClient::new(parts.http),
        RedisLoginThrottle::new(parts.redis.clone(), parts.keys.clone()),
        flows(),
        Arc::clone(&sessions),
        UlidGen,
    ));
    let kek = PgKekStore::new(parts.pools);
    let state =
        kek.state()
            .await
            .map_err(fail(LICENSE_EVALUATION, Exit::Dependency, "postgres_error"))?;
    let subkeys = Arc::new(KeyRingSubkeys::new(Arc::clone(parts.keyring), &state));
    // The management throttle only counts windowed calls; the permit lifetime of this limiter is
    // never used.
    let admin_limiter = Arc::new(RedisLimiter::new(
        parts.redis.clone(),
        parts.keys.clone(),
        std::time::Duration::from_secs(30),
    ));
    let admin_throttle = Arc::new(AdminThrottle::new(
        admin_limiter,
        AdminThrottleConfig {
            read_per_min: cfg.admin.rate_limit.read_per_min,
            write_per_min: cfg.admin.rate_limit.write_per_min,
            expensive_per_min: cfg.admin.rate_limit.expensive_per_min,
            invitation_per_min: cfg.admin.rate_limit.invitation_per_min,
        },
    ));
    let invitations = Arc::new(Onboarding {
        invitations: PgInvitationRepo::new(parts.pools),
        delivery,
        tenancy: PgTenancyRepo::new(parts.pools),
        hasher: Argon2Hasher::new(),
        breached: HibpClient::new(parts.http),
        sessions: Arc::clone(&sessions),
        subkeys: Arc::clone(&subkeys),
        clock: SystemClock,
        ids: UlidGen,
        license: parts.license.clone(),
        invite_throttle: Arc::clone(&admin_throttle) as Arc<dyn AdminRateGate>,
        public_base_url: base_url.clone(),
    });
    let scim = Arc::new(Scim::new(
        ScimStores {
            repo: PgScimRepo::new(parts.pools, Arc::new(UlidGen)),
            identity: identity_repo.clone(),
            directory: directory.clone(),
            gate: gate.clone(),
            license: parts.license.clone(),
        },
        UlidGen,
        SystemClock,
        OsSecretRng,
        base_url.as_str(),
    ));
    let throttle = Arc::new(ConfiguredThrottle::new(
        RedisLoginThrottle::new(parts.redis.clone(), parts.keys.clone()),
        directory.clone(),
    ));
    let txt = TxtResolver::system().map_err(fail(
        LICENSE_EVALUATION,
        Exit::Other,
        "dns_resolver_invalid",
    ))?;
    let admin_auth = AdminAuth::new(Arc::clone(&api), Arc::clone(&sessions), edge.clone())
        .with_throttle(admin_throttle)
        .with_header_names(Arc::new(DirectoryHeaders(directory.clone())));
    let license_api = Arc::new(LicenseApi::new(
        Arc::clone(&service),
        Arc::clone(&providers),
    ));
    let me_routes = admin::me::profile_router(
        admin_auth.clone(),
        Arc::new(MeService::new(
            PgTenancyRepo::new(parts.pools),
            Arc::clone(&license_api),
        )),
        edge.clone(),
    );
    let admin = AdminState {
        auth: admin_auth.clone(),
        bootstrap: Arc::new(Bootstrapper::new(
            Arc::clone(parts.authenticator),
            Argon2Hasher::new(),
        )),
        license: Arc::clone(&license_api),
        providers,
        scim: Arc::clone(&scim),
        domains: Arc::new(EmailDomains::new(
            PgDomainRepo::new(parts.pools, Arc::new(UlidGen)),
            txt,
            UlidGen,
        )),
        identities: Arc::new(IdentityLinks::new(
            PgUserIdentityRepo::new(parts.pools),
            UlidGen,
            parts.license.clone(),
        )),
        sessions: Arc::clone(&sessions),
        invitations: Arc::clone(&invitations),
        local: Arc::clone(&local),
        diagnostics: Arc::new(
            ProviderDiagnostics::new(
                directory.clone(),
                oidc,
                jwt.clone(),
                secrets(&parts),
                introspector,
                webhooks(&parts, &policy),
                saml,
                flows(),
                parts.license.clone(),
                &base_url,
            )
            .map_err(fail(LICENSE_EVALUATION, Exit::Config, "sso_config_invalid"))?,
        ),
        invitation_creation: InvitationCreation::Mounted,
        edge: edge.clone(),
    };
    let playground = Arc::new(
        Keys::new(
            KeyStores {
                repo: PgKeyRepo::new(parts.pools),
                idempotency: PgIdempotencyRepo::new(parts.pools),
                tenancy: PgTenancyRepo::new(parts.pools),
            },
            OsSecretRng,
            SystemClock,
            UlidGen,
            cfg.keys.rotation_policy(),
            gate.clone(),
        )
        .with_cli_login_ttl(cfg.keys.cli_login_ttl)
        .map_err(fail(LICENSE_EVALUATION, Exit::Config, "config_invalid"))?,
    );
    let key_views = Arc::new(KeyViews::new(
        PgKeyAdminRepo::new(parts.pools),
        PgIdempotencyRepo::new(parts.pools),
        PgKeyRepo::new(parts.pools),
        PgTenancyRepo::new(parts.pools),
        SystemClock,
        UlidGen,
        gate.clone(),
    ));
    let key_view_routes = admin::keys::views_router(admin_auth.clone(), key_views, edge.clone());
    let playground_routes =
        admin::me::playground_router(admin_auth.clone(), Arc::clone(&playground), edge.clone())
            .merge(admin::keys::router(
                admin_auth.clone(),
                playground,
                edge.clone(),
            ));
    let tenancy_admin = Arc::new(TenancyAdmin::new(
        Tenancy::new(
            PgTenancyRepo::new(parts.pools),
            UlidGen,
            parts.license.clone(),
        ),
        PgTenancyAdminRepo::new(parts.pools),
        gate.clone(),
    ));
    let tenancy_a_routes =
        admin::teams::router(admin_auth.clone(), Arc::clone(&tenancy_admin), edge.clone())
            .merge(admin::organizations::router(
                admin_auth.clone(),
                Arc::clone(&tenancy_admin),
                edge.clone(),
            ))
            .merge(admin::projects::router(
                admin_auth.clone(),
                Arc::clone(&tenancy_admin),
                edge.clone(),
            ))
            .merge(admin::members::router(
                admin_auth.clone(),
                tenancy_admin,
                edge.clone(),
            ));
    let tenancy_of = || {
        Tenancy::new(
            PgTenancyRepo::new(parts.pools),
            UlidGen,
            parts.license.clone(),
        )
    };
    let user_admin = Arc::new(UserAdmin::new(
        tenancy_of(),
        PgUserAdminRepo::new(parts.pools),
        PgServiceAccountTagRepo::new(parts.pools),
        cfg.admin.limits.bulk_max_items,
    ));
    let end_user_admin = Arc::new(EndUserAdmin::new(
        tenancy_of(),
        PgEndUserAdminRepo::new(parts.pools),
        PgEndUserRepo::new(parts.pools, Arc::new(UlidGen)),
    ));
    let tenancy_b_routes =
        admin::users::router(admin_auth.clone(), user_admin, end_user_admin, edge.clone())
            .merge(admin::tenant_objects::router(
                admin_auth.clone(),
                Arc::new(LimitTemplateAdmin::new(
                    tenancy_of(),
                    PgLimitTemplateRepo::new(parts.pools),
                )),
                Arc::new(GrantAdmin::new(
                    tenancy_of(),
                    PgGrantAdminRepo::new(parts.pools),
                )),
                edge.clone(),
            ))
            .merge(admin::tenant_objects::roles_router(
                admin_auth.clone(),
                edge.clone(),
            ));
    let budgets = Arc::new(BudgetAdmin::new(
        PgBillingRepo::new(parts.pools, cfg.billing.billing_config(), Arc::new(UlidGen)),
        PgBudgetReadRepo::new(parts.pools),
        PgTenancyRepo::new(parts.pools),
        SystemClock,
    ));
    let budget_routes = admin::budgets::router(admin_auth.clone(), budgets, edge.clone());
    let spend_routes = admin::spend::router(
        admin_auth.clone(),
        Arc::new(SpendAdmin::new(
            PgSpendReadRepo::new(parts.pools),
            PgTenancyRepo::new(parts.pools),
        )),
        edge.clone(),
    )
    .merge(admin::exports::router(
        admin_auth.clone(),
        Arc::new(ExportAdmin::new(PgSpendExports::new(parts.pools), UlidGen)),
        edge.clone(),
    ));
    let billing_ops = Arc::new(BillingOpsAdmin::new(
        PgBillingOpsRepo::new(parts.pools),
        ManualResolution::new(
            PgBillingRepo::new(parts.pools, cfg.billing.billing_config(), Arc::new(UlidGen)),
            parts.instance,
        ),
        PgIdempotencyRepo::new(parts.pools),
        UlidGen,
        SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).map_err(fail(
            LICENSE_EVALUATION,
            Exit::Config,
            "redactor_invalid",
        ))?,
        Arc::new(HeartbeatWorkerCheck::new(
            PgInstanceRegistry::new(parts.pools),
            SystemClock,
            cfg.heartbeat.ttl,
        )),
    ));
    let billing_ops_routes =
        admin::billing_ops::router(admin_auth.clone(), billing_ops, edge.clone());
    let billing_imports = Arc::new(BillingImport::new(
        PgBillingRepo::new(parts.pools, cfg.billing.billing_config(), Arc::new(UlidGen)),
        PgIdempotencyRepo::new(parts.pools),
        UlidGen,
        cfg.billing.maintenance,
        cfg.admin.limits.bulk_max_items,
    ));
    let billing_import_routes =
        admin::billing_import::router(admin_auth.clone(), billing_imports, edge.clone());
    let external_log_routes = admin::external_logs::router(
        admin_auth.clone(),
        Arc::new(litellm_app::admin::external_logs::ExternalLogs::new(
            litellm_infra_postgres::integrations::PgExternalLogRepo::new(parts.pools),
            UlidGen,
        )),
        edge.clone(),
    );
    let settings = Arc::new(
        SettingsAdmin::new(
            PgSettingsRepo::new(parts.pools),
            UlidGen,
            gate.clone(),
            cfg.retention.body_retention_cap_days,
            cfg.request_log.pattern_limits(),
        )
        .with_global_groups(Arc::new(
            litellm_infra_postgres::admin_models::PgModelAdminRepo::new(parts.pools),
        )),
    );
    let settings_routes =
        admin::settings::router(admin_auth.clone(), Arc::clone(&settings), edge.clone())
            .merge(admin::settings::public_router(settings));
    let sso = Arc::new(sso);
    let ui_config = {
        let sso = Arc::clone(&sso);
        let auth = Arc::clone(parts.authenticator);
        let settings = PgSettingsRepo::new(parts.pools);
        let data_plane_url = cfg.console.data_plane_url.clone();
        Arc::new(FnUiConfig(move || {
            let sso = Arc::clone(&sso);
            let auth = Arc::clone(&auth);
            let settings = settings.clone();
            let data_plane_url = data_plane_url.clone();
            Box::pin(async move {
                let ui = settings
                    .get("ui-settings", None, None)
                    .await
                    .map_err(|_| ())?
                    .and_then(|row| serde_json::from_value::<UiSettings>(row.value).ok());
                let hub = settings
                    .get("hub", None, None)
                    .await
                    .map_err(|_| ())?
                    .and_then(|row| serde_json::from_value::<HubSettings>(row.value).ok());
                let initialized =
                    auth.bootstrap_state().await.map_err(|_| ())? == BootstrapState::Initialized;
                Ok(UiConfigView {
                    theme: ui.as_ref().and_then(|u| u.theme.clone()),
                    banner: ui.as_ref().and_then(|u| u.banner.clone()),
                    has_logo: settings
                        .asset(AssetKind::Logo)
                        .await
                        .map_err(|_| ())?
                        .is_some(),
                    has_favicon: settings
                        .asset(AssetKind::Favicon)
                        .await
                        .map_err(|_| ())?
                        .is_some(),
                    nav_visibility: ui
                        .as_ref()
                        .map(|u| u.nav_visibility.clone())
                        .unwrap_or_default(),
                    page_access: ui
                        .as_ref()
                        .map(|u| u.page_access.clone())
                        .unwrap_or_default(),
                    default_language: ui.map_or_else(|| "en".to_owned(), |u| u.default_language),
                    providers: sso
                        .login_providers()
                        .into_iter()
                        .map(|p| LoginProviderView {
                            id: p.id.to_string(),
                            name: p.name,
                            kind: p.kind.name().to_owned(),
                        })
                        .collect(),
                    bootstrap_initialized: initialized,
                    public_catalog: hub.is_some_and(|h| h.public_catalog),
                    data_plane_base_url: data_plane_url,
                })
            }) as BoxFuture<'static, Result<UiConfigView, ()>>
        }))
    };
    let ui_config_routes = litellm_api_http::ui_config::router(ui_config);
    let audit_routes = admin::audit::router(
        admin_auth.clone(),
        Arc::new(AuditAdmin::new(PgAuditReadRepo::new(parts.pools))),
        edge.clone(),
    );
    let public_limiter = Arc::new(cfg.public_catalog.limiter());
    let model_hub_routes = litellm_api_http::model_hub::router(
        Arc::new(litellm_app::admin::model_hub::PublicModelHub::new(
            litellm_infra_postgres::admin_models::PgPublicModelGroups::new(parts.pools),
            litellm_infra_postgres::admin_models::PgPublicAgents::new(parts.pools),
            PgSettingsRepo::new(parts.pools),
            Arc::new(crate::models_wiring::catalog_info(parts.snapshot.clone())),
            public_base_url(cfg)?,
        )),
        Arc::clone(&public_limiter),
        edge.clone(),
    );
    let public_edge = edge.clone();
    let surfaces = auth_v1::router(AuthV1State {
        sso,
        local,
        sessions: Arc::clone(&sessions),
        edge: edge.clone(),
    })
    .merge(onboarding::router(OnboardingState {
        onboarding: invitations,
        throttle: Arc::clone(&throttle),
        edge: edge.clone(),
    }))
    .merge(scim::router(ScimState {
        scim,
        throttle,
        edge,
    }))
    .merge(admin::router(admin))
    .merge(me_routes)
    .merge(playground_routes)
    .merge(settings_routes)
    .merge(budget_routes)
    .merge(spend_routes)
    .merge(billing_ops_routes)
    .merge(billing_import_routes)
    .merge(external_log_routes)
    .merge(key_view_routes)
    .merge(tenancy_a_routes)
    .merge(tenancy_b_routes)
    .merge(audit_routes)
    .merge(crate::pricing_wiring::routes(
        &parts,
        &admin_auth,
        &public_edge,
        &gate,
        &*subkeys,
    ))
    .merge(crate::passthrough_wiring::routes(
        &parts,
        &admin_auth,
        &public_edge,
        &gate,
        (&subkeys, &api),
    ))
    .merge(ui_config_routes)
    .merge(model_hub_routes);
    Ok(Identity {
        api,
        gate,
        surfaces,
        admin_auth,
        sessions: Arc::clone(&sessions),
        edge: public_edge,
        public_limiter,
        directory,
        evaluator,
        service,
        license_repo,
        license: parts.license.clone(),
        subkeys,
        kek,
        jwt,
        resolver: Arc::new(orchestrator(&sessions)),
    })
}

/// The identity provider side of the OAuth exchange grants: assertions are judged by the JWT
/// authentication of the API chain, and the users and teams they stand for are the ones its
/// requests resolve.
pub(crate) type PgAssertions<T> = IdentityAssertions<PgIdentityRepo, JwtVerifier, Orchestrator, T>;

impl Identity {
    /// The exchange grants' view of the identity providers; `teams` lists the teams of a user.
    pub(crate) fn assertions<T: UserTeams + 'static>(&self, teams: T) -> Arc<PgAssertions<T>> {
        Arc::new(IdentityAssertions::new(
            self.directory.clone(),
            self.jwt.clone(),
            Arc::clone(&self.resolver),
            teams,
            Arc::new(self.gate.clone()),
        ))
    }

    /// The identity provider directory, which the MCP assertion renewal reads providers from.
    pub(crate) fn directory(&self) -> IdentityDirectory<PgIdentityRepo> {
        self.directory.clone()
    }

    /// The subkeys of the active KEK, for the MCP sealed state.
    pub(crate) fn subkeys(&self) -> Arc<KeyRingSubkeys> {
        Arc::clone(&self.subkeys)
    }

    /// The header names the HTTP edge collects for the authentication chain.
    pub(crate) fn auth_headers(&self) -> Arc<dyn AuthHeaderNames> {
        Arc::new(DirectoryHeaders(self.directory.clone()))
    }

    /// The public and management routes; mounted on the roles that serve them (§4.1).
    pub(crate) fn surfaces(&self) -> Router {
        self.surfaces.clone()
    }

    /// The license handle, for the groups other phases mount and the system warnings.
    pub(crate) fn license(&self) -> LicenseHandle {
        self.license.clone()
    }

    /// The login sessions, which the authorization server authenticates its browser steps with.
    pub(crate) fn sessions(&self) -> Arc<PgSessions> {
        Arc::clone(&self.sessions)
    }

    /// The authentication of the management routes, for the groups other phases mount.
    pub(crate) fn admin_auth(&self) -> PgAdminAuth {
        self.admin_auth.clone()
    }

    pub(crate) fn edge(&self) -> PublicEdge {
        self.edge.clone()
    }

    /// The window the public catalog routes (the hubs and the reference documents) share per
    /// client address.
    pub(crate) fn public_limiter(&self) -> Arc<litellm_api_http::mcp::public::IpLimiter> {
        Arc::clone(&self.public_limiter)
    }

    /// The leader-elected jobs of the license and the identity domain claims (§8.16, D35), on
    /// every role.
    pub(crate) fn jobs(&self, pools: &PgPools) -> Result<Vec<Box<dyn DynJob>>, StartupError> {
        let resolver = TxtResolver::system().map_err(fail(
            LICENSE_EVALUATION,
            Exit::Other,
            "dns_resolver_invalid",
        ))?;
        Ok(vec![
            Box::new(LicenseClockTick {
                repo: self.license_repo.clone(),
            }),
            Box::new(LicenseStateRecord {
                repo: self.license_repo.clone(),
                handle: self.license.clone(),
            }),
            Box::new(LicenseUsageReconcile {
                repo: self.license_repo.clone(),
                handle: self.license.clone(),
            }),
            Box::new(DomainClaimVerify {
                repo: PgDomainRepo::new(pools, Arc::new(UlidGen)),
                resolver,
            }),
        ])
    }

    /// Starts what follows the configuration: the identity directory and the license evaluation
    /// follow its invalidations, and the onboarding keys follow the KEK rotation state.
    pub(crate) fn follow(&self, snapshot: &SnapshotHandle, tasks: Tasks<'_>) {
        let Tasks { stop, set } = tasks;
        let directory = self.directory.clone();
        let directory_snapshot = snapshot.clone();
        let directory_stop = stop.clone();
        set.spawn(async move { directory.run(directory_snapshot, directory_stop).await });
        let evaluator = Arc::clone(&self.evaluator);
        let evaluator_snapshot = snapshot.clone();
        let evaluator_stop = stop.clone();
        set.spawn(async move { evaluator.run(evaluator_snapshot, evaluator_stop).await });
        let subkeys = Arc::clone(&self.subkeys);
        let kek = self.kek.clone();
        let kek_snapshot = snapshot.clone();
        let kek_stop = stop.clone();
        set.spawn(async move { follow_kek_state(subkeys, kek, kek_snapshot, kek_stop).await });
    }

    /// The `license_evaluation` step (§8.12): the clock's high-water mark, the one-time import of
    /// the configured file, and the first evaluation. A license that cannot be read, verified or
    /// evaluated is a warning: the instance serves with the community entitlements (L-1).
    pub(crate) async fn license_evaluation(&self, cfg: &BootstrapConfig, resolver: &Resolver) {
        if let Err(error) = self.license_repo.startup_high_water().await {
            tracing::warn!(%error, "license_clock_unavailable: the high-water mark was not raised");
        }
        self.import_once(cfg, resolver).await;
        match self.evaluator.evaluate_once().await {
            Ok(evaluation) => {
                tracing::info!(state = evaluation.state.name(), "license_evaluated");
            }
            Err(error) => {
                tracing::warn!(%error, "license_evaluation_failed: the community entitlements are in force");
            }
        }
    }

    async fn import_once(&self, cfg: &BootstrapConfig, resolver: &Resolver) {
        let envelope = match (&cfg.license.import_file, &cfg.license.import_secret_ref) {
            (Some(path), _) => match tokio::fs::read(path).await {
                Ok(bytes) => bytes,
                Err(error) => {
                    tracing::warn!(kind = ?error.kind(), "license_import_unreadable: the import file was not read");
                    return;
                }
            },
            (None, Some(reference)) => match resolver.resolve(reference).await {
                Ok(secret) => secret.expose().as_bytes().to_vec(),
                Err(error) => {
                    tracing::warn!(%error, "license_import_unreadable: the import reference was not resolved");
                    return;
                }
            },
            (None, None) => return,
        };
        match self.service.import_bootstrap(&envelope).await {
            Ok(report) => {
                tracing::info!(licenses = report.licenses.len(), "license_import_done");
            }
            Err(litellm_app::license::LicenseError::Rejected(rejection)) => {
                tracing::warn!(event = "license.rejected", %rejection, "the import file was refused");
            }
            Err(error) => {
                tracing::warn!(%error, "license_import_failed: the import file was not stored");
            }
        }
    }
}

/// Keeps the onboarding keys on the KEK rotation state: re-read on every global invalidation,
/// which a rotation's activation and completion both raise.
async fn follow_kek_state(
    subkeys: Arc<KeyRingSubkeys>,
    kek: PgKekStore,
    snapshot: SnapshotHandle,
    stop: CancellationToken,
) {
    let mut invalidations = snapshot.subscribe_invalidations();
    loop {
        tokio::select! {
            () = stop.cancelled() => return,
            changed = invalidations.changed() => {
                if changed.is_err() {
                    return;
                }
            }
        }
        match kek.state().await {
            Ok(state) => subkeys.follow(&state),
            Err(error) => {
                tracing::warn!(%error, "kek_state_unavailable: the onboarding keys keep the last state");
            }
        }
    }
}
