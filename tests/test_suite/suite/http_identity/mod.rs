//! P6 HTTP identity surface: credential and client-IP extraction (plan Task 9′, R-5), and the
//! public routes `/auth/v1/*`, `/onboarding/*` and `/scim/v2/*` (plan Task 28) over PostgreSQL
//! and Redis, driven in process through `tower::ServiceExt::oneshot`.

mod admin_agents;
mod admin_audit;
mod admin_billing_import;
mod admin_billing_ops;
mod admin_branch_dependent_routes;
mod admin_budgets;
mod admin_claude_code_plugin_read;
mod admin_cli_login_keys;
mod admin_collab;
mod admin_collab_accounts;
mod admin_collab_agents;
mod admin_collab_mcp;
mod admin_collab_remote;
mod admin_collab_resources;
mod admin_conventions;
mod admin_diagnostics;
mod admin_external_logs;
mod admin_gateway_tokens;
mod admin_health;
mod admin_identity;
mod admin_invitations;
mod admin_keys;
mod admin_legacy_login_license;
mod admin_legacy_management_routes;
pub(crate) mod admin_license;
mod admin_mcp;
mod admin_mcp_stdio;
mod admin_me;
mod admin_models;
mod admin_ops;
mod admin_parity;
mod admin_passthrough;
mod admin_platform_resources;
mod admin_playground;
mod admin_policies;
mod admin_policy_templates;
mod admin_pricing;
mod admin_prompts;
mod admin_provider_budget_routes;
mod admin_release_check;
mod admin_request_logs;
mod admin_routing_subscriptions;
mod admin_samples;
mod admin_sandbox;
mod admin_scim;
mod admin_search_tools;
mod admin_settings;
mod admin_settings_legacy_equivalents;
mod admin_spend;
mod admin_spend_exports;
mod admin_spend_legacy_routes;
mod admin_system_dependencies;
mod admin_teams;
mod admin_tenancy;
mod admin_tenancy_objects;
mod admin_throttle;
mod admin_ui_plugins;
mod admin_workflows_compliance;
mod auth_v1;
mod extract;
mod onboarding;
mod public_catalog;
mod public_model_hub;
mod scim;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use crate::support::license_kit::{Applier, Condition};
use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::response::Response;
use http::header::{CONTENT_TYPE, COOKIE, SET_COOKIE};
use http::{Method, Request};
use jiff::{SignedDuration, Timestamp};
use litellm_api_http::client_ip::TrustedProxies;
use litellm_api_http::session::{CookieConfig, PublicEdge};
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::local::{ConfiguredThrottle, LocalLogin};
use litellm_app::identity::login::{LoginOrchestrator, NoSsoWebhook};
use litellm_app::identity::sessions::Sessions;
use litellm_app::identity::sso::Sso;
use litellm_app::license::{GateCounters, LicenseEvaluator, LicenseHandle, LicenseService};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::identity::mapping::RoleSync;
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{IdentityProviderId, LicenseId, OrgId, TeamId, UserId};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_identity::saml::BergshamraSamlVerifier;
use litellm_infra_identity::{Argon2Hasher, HibpClient, OidcSettings, OpenIdClient};
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisFlowStore, RedisLoginThrottle, RedisSessionStore,
};
use litellm_license_signer::{sign_license, sign_srl};
use litellm_ports::identity::{
    IdentityRepo, IdpError, LoginRepo, NewProvider, OidcCredentials, PasswordHasher, ProviderDraft,
    ProviderMode, ProviderRow, SamlCredentials, SpKeys,
};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry, NewOrg, NewTeam, NewUser};
use litellm_test_suite::license_keys::TestKeys;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use tower::ServiceExt;
use ulid::Ulid;

use crate::infra_identity::webhook::loopback_policy;
use crate::infra_redis::limiter::connect;

pub(super) const PASSWORD: &str = "correct horse battery staple";
pub(super) const BASE_URL: &str = "https://gw.example.test/";
const DAY: SignedDuration = SignedDuration::from_hours(24);

pub(super) type Sess = Sessions<PgLoginRepo, RedisSessionStore, SystemClock, PgIdentityRepo>;
pub(super) type Login = LocalLogin<
    PgLoginRepo,
    Argon2Hasher,
    HibpClient,
    RedisLoginThrottle,
    RedisFlowStore,
    RedisSessionStore,
    SystemClock,
    PgIdentityRepo,
    UlidGen,
>;
pub(super) type TestSso = Sso<
    PgLoginRepo,
    RedisSessionStore,
    SystemClock,
    PgIdentityRepo,
    UlidGen,
    NoSsoWebhook,
    RedisFlowStore,
    OpenIdClient,
    Secrets,
    BergshamraSamlVerifier,
    Secrets,
>;

/// The client secret of the OIDC provider, when it has one; the gateway has no SAML signing keys.
pub(super) struct Secrets(pub(super) Option<SecretValue>);

impl OidcCredentials for Secrets {
    async fn client_secret(&self, _p: &ProviderRow) -> Result<Option<SecretValue>, IdpError> {
        Ok(self.0.clone())
    }
}

impl SamlCredentials for Secrets {
    async fn sp_keys(&self, _p: &ProviderRow) -> Result<Option<SpKeys>, IdpError> {
        Ok(None)
    }
}

pub(super) fn audit() -> AuditEntry {
    AuditEntry {
        id: litellm_domain::ids::EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

/// The databases, the services every route group needs, and the license machinery.
pub(super) struct Base {
    _db: TestDb,
    pub(super) pool: sqlx::PgPool,
    pub(super) pools: PgPools,
    pub(super) root: Actor,
    pub(super) org: OrgId,
    pub(super) team: TeamId,
    pub(super) redis: TestRedis,
    pub(super) client: RedisClient,
    pub(super) identity: PgIdentityRepo,
    pub(super) logins: PgLoginRepo,
    pub(super) directory: IdentityDirectory<PgIdentityRepo>,
    pub(super) sessions: Arc<Sess>,
    pub(super) http: HttpClients,
    pub(super) license: LicenseHandle,
    service: Arc<LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>>,
    evaluator: LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>,
    keys: TestKeys,
    tenancy: Tenancy<PgTenancyRepo, UlidGen>,
}

impl Base {
    pub(super) async fn new(case: &str) -> Base {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let cfg = PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-http-identity".to_owned(),
            close_timeout: Duration::from_secs(30),
        };
        let pools = PgPools::connect(&cfg).await.unwrap();
        let root_user = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email, platform_role) VALUES ($1, 'root@example.test', 'platform_admin')",
            to_uuid(root_user.ulid())
        )
        .execute(&pool)
        .await
        .unwrap();
        let root = Actor {
            subject: Subject {
                caller: Caller::Session { user: root_user },
                grants: vec![RoleGrant {
                    role: Role::PlatformAdmin,
                    scope: RoleScope::Platform,
                }],
            },
            audit_id: root_user.to_string(),
        };
        let keys = TestKeys::load().unwrap();
        let license_repo = PgLicenseRepo::new(&pools, Arc::new(UlidGen));
        let (license, writer) = LicenseHandle::new();
        let verifier = || Ed25519Verifier::new(keys.trusted().unwrap());
        let evaluator = LicenseEvaluator::new(license_repo.clone(), verifier(), writer);
        let service = Arc::new(LicenseService::new(
            license_repo,
            verifier(),
            license.clone(),
            Arc::new(GateCounters::default()),
            UlidGen,
        ));
        let tenancy = Tenancy::new(PgTenancyRepo::new(&pools), UlidGen, license.clone());
        let org = tenancy
            .create_org(
                &root,
                NewOrg {
                    name: "acme".to_owned(),
                },
            )
            .await
            .unwrap();
        let team = tenancy
            .create_team(
                &root,
                NewTeam {
                    org,
                    name: "core".to_owned(),
                    limit_policy: None,
                    allowed_models: None,
                },
            )
            .await
            .unwrap();
        let redis = TestRedis::new(case).unwrap();
        let client = connect(&redis).await;
        let identity = PgIdentityRepo::new(&pools);
        let logins = PgLoginRepo::new(&pools);
        let directory = IdentityDirectory::load(identity.clone()).await.unwrap();
        let sessions = Arc::new(Sessions::new(
            Arc::new(logins.clone()),
            RedisSessionStore::new(client.clone(), KeySpace::new(redis.prefix())),
            directory.clone(),
            SystemClock,
            Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(&pools)),
        ));
        Base {
            _db: db,
            pool,
            pools,
            root,
            org,
            team,
            redis,
            client,
            identity,
            logins,
            directory,
            sessions,
            http: HttpClients::new(HttpConfig::default()).unwrap(),
            license,
            service,
            evaluator,
            keys,
            tenancy,
        }
    }

    fn keyspace(&self) -> KeySpace {
        KeySpace::new(self.redis.prefix())
    }

    pub(super) fn throttle(&self) -> RedisLoginThrottle {
        RedisLoginThrottle::new(self.client.clone(), self.keyspace())
    }

    /// The source throttle of the token routes, counting with the configured parameters.
    pub(super) fn gate(&self) -> ConfiguredThrottle<RedisLoginThrottle, PgIdentityRepo> {
        ConfiguredThrottle::new(self.throttle(), self.directory.clone())
    }

    /// Sets `auth.login_throttle.max_failures` of the platform and reloads the directory.
    pub(super) async fn set_max_failures(&self, max_failures: u32) {
        let (mut settings, version) = self.identity.get_auth_settings().await.unwrap();
        settings.login_throttle.max_failures = max_failures;
        self.identity
            .update_auth_settings(&audit(), version, &settings, false)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
    }

    pub(super) fn flows(&self) -> RedisFlowStore {
        RedisFlowStore::new(self.client.clone(), self.keyspace())
    }

    pub(super) fn local_login(&self) -> Arc<Login> {
        Arc::new(LocalLogin::new(
            Argon2Hasher::new(),
            HibpClient::new(&self.http),
            self.throttle(),
            self.flows(),
            Arc::clone(&self.sessions),
            UlidGen,
        ))
    }

    pub(super) fn sso(&self) -> Arc<TestSso> {
        self.sso_with(None)
    }

    pub(super) fn sso_with(&self, client_secret: Option<SecretValue>) -> Arc<TestSso> {
        self.sso_returning_to(client_secret, None)
    }

    /// An `Sso` whose logins that name no path end at `default_return_to`.
    pub(super) fn sso_returning_to(
        &self,
        client_secret: Option<SecretValue>,
        default_return_to: Option<&str>,
    ) -> Arc<TestSso> {
        let settings = OidcSettings {
            platform_policy: loopback_policy(),
            jwks_refresh_cooldown: Duration::ZERO,
            ..OidcSettings::default()
        };
        let login = LoginOrchestrator::new(
            Arc::clone(&self.sessions),
            self.license.clone(),
            UlidGen,
            NoSsoWebhook,
        );
        let sso = Sso::new(
            Arc::clone(&self.sessions),
            login,
            self.flows(),
            OpenIdClient::with_settings(HttpClients::new(HttpConfig::default()).unwrap(), settings),
            Secrets(client_secret),
            BergshamraSamlVerifier::new(),
            Secrets(None),
            self.license.clone(),
            &url::Url::parse(BASE_URL).unwrap(),
        )
        .unwrap();
        let sso = match default_return_to {
            Some(path) => sso.with_default_return_to(path).unwrap(),
            None => sso,
        };
        Arc::new(sso)
    }

    /// A user with a local password.
    pub(super) async fn user_with_password(&self, email: &str, password: &str) -> UserId {
        let user = self
            .tenancy
            .create_user(
                &self.root,
                NewUser {
                    email: email.to_owned(),
                    platform_role: None,
                },
            )
            .await
            .unwrap();
        let phc = Argon2Hasher::new()
            .hash(&SecretValue::new(password))
            .await
            .unwrap();
        self.logins
            .set_password(&audit(), user, &phc)
            .await
            .unwrap();
        user
    }

    pub(super) async fn provider(
        &self,
        id: IdentityProviderId,
        owner: Option<OrgId>,
        kind: ProviderKind,
        config: Value,
    ) {
        let draft = ProviderDraft {
            owner_org: owner,
            name: format!("provider-{id}"),
            kind,
            enabled: true,
            mode: ProviderMode::Active,
            config,
            credential_id: None,
            aux_credential_id: None,
            max_role: Role::OrgAdmin,
            role_sync: RoleSync::Sync,
            jit_enabled: true,
        };
        let new = NewProvider {
            id,
            draft,
            created_by_user: None,
            created_by_role: Some(Role::PlatformAdmin),
        };
        self.identity
            .create_provider(&audit(), &new, None)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
    }

    async fn pg_now(&self) -> Timestamp {
        let us = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "us!""#
        )
        .fetch_one(&self.pool)
        .await
        .unwrap();
        ts_from_micros(us).unwrap()
    }

    /// Imports a license for `features` signed with the test key and publishes its evaluation.
    pub(super) async fn grant(&self, features: &[&str]) {
        let envelope = self.license_envelope(features).await;
        self.service
            .import(&self.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        self.evaluate().await;
    }

    /// Brings the stored licenses to `condition` for `features` and publishes the evaluation.
    pub(crate) async fn condition(&self, condition: Condition, features: &[&str]) {
        Applier {
            keys: &self.keys,
            pool: &self.pool,
            root: &self.root,
            service: self.service.as_ref(),
            evaluator: &self.evaluator,
        }
        .apply(condition, features)
        .await;
    }

    /// Publishes the evaluation of the licenses stored now.
    pub(super) async fn evaluate(&self) {
        self.evaluator.evaluate_once().await.unwrap();
    }

    /// A license for `features` signed with the test key, valid around the database's now.
    pub(super) async fn license_envelope(&self, features: &[&str]) -> Vec<u8> {
        let now = self.pg_now().await;
        let key = self.keys.key("lic-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "license_id": LicenseId::new(Ulid::new()).to_string(),
            "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
            "issued_at": (now - DAY).to_string(),
            "not_before": (now - DAY * 200).to_string(),
            "expires_at": (now + DAY * 100).to_string(),
            "grace_days": 14,
            "features": features,
            "limits": json!({}),
        }))
        .unwrap();
        sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap()
    }

    pub(super) fn srl_envelope(&self, sequence: u64, revoked: LicenseId) -> Vec<u8> {
        let key = self.keys.key("srl-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "srl_id": format!("srl-{sequence}"),
            "sequence": sequence,
            "issued_at": "2026-01-01T00:00:00Z",
            "revoked": [{
                "license_id": revoked.to_string(),
                "revoked_at": "2026-01-01T00:00:00Z",
                "reason": "test",
            }],
        }))
        .unwrap();
        sign_srl(&payload, &key.signer(), &key.trusted_key()).unwrap()
    }
}

pub(super) fn edge(trusted_cidrs: &[&str], secure: bool, domain: Option<&str>) -> PublicEdge {
    PublicEdge {
        trusted_proxies: TrustedProxies {
            cidrs: trusted_cidrs.iter().map(|c| c.parse().unwrap()).collect(),
            xff_hops: 1,
        },
        cookies: CookieConfig {
            secure,
            domain: domain.map(str::to_owned),
        },
    }
}

pub(super) fn peer(ip: [u8; 4]) -> SocketAddr {
    SocketAddr::from((ip, 50_000))
}

pub(super) struct Req {
    method: Method,
    uri: String,
    headers: Vec<(String, String)>,
    body: Body,
    peer: SocketAddr,
}

impl Req {
    pub(super) fn new(method: Method, uri: &str) -> Req {
        Req {
            method,
            uri: uri.to_owned(),
            headers: Vec::new(),
            body: Body::empty(),
            peer: peer([203, 0, 113, 9]),
        }
    }

    pub(super) fn get(uri: &str) -> Req {
        Req::new(Method::GET, uri)
    }

    pub(super) fn post(uri: &str) -> Req {
        Req::new(Method::POST, uri)
    }

    pub(super) fn header(mut self, name: &str, value: &str) -> Req {
        self.headers.push((name.to_owned(), value.to_owned()));
        self
    }

    pub(super) fn cookie(self, value: &str) -> Req {
        self.header(COOKIE.as_str(), value)
    }

    pub(super) fn from(mut self, peer_ip: [u8; 4]) -> Req {
        self.peer = peer(peer_ip);
        self
    }

    pub(super) fn json(self, body: &Value) -> Req {
        let mut req = self.header(CONTENT_TYPE.as_str(), "application/json");
        req.body = Body::from(body.to_string());
        req
    }

    pub(super) fn raw(self, content_type: &str, body: Vec<u8>) -> Req {
        let mut req = self.header(CONTENT_TYPE.as_str(), content_type);
        req.body = Body::from(body);
        req
    }

    pub(super) async fn send(self, router: &Router) -> Response {
        let mut builder = Request::builder().method(self.method).uri(self.uri);
        for (name, value) in &self.headers {
            builder = builder.header(name, value);
        }
        let mut request = builder.body(self.body).unwrap();
        request.extensions_mut().insert(ConnectInfo(self.peer));
        router.clone().oneshot(request).await.unwrap()
    }
}

pub(super) fn header(resp: &Response, name: &str) -> Option<String> {
    resp.headers()
        .get(name)
        .map(|v| v.to_str().unwrap().to_owned())
}

pub(super) fn set_cookies(resp: &Response) -> Vec<String> {
    resp.headers()
        .get_all(SET_COOKIE)
        .iter()
        .map(|v| v.to_str().unwrap().to_owned())
        .collect()
}

/// A `Set-Cookie` line taken apart.
pub(super) struct SetCookie {
    pub(super) name: String,
    pub(super) value: String,
    pub(super) attributes: Vec<String>,
}

impl SetCookie {
    pub(super) fn parse(line: &str) -> SetCookie {
        let mut parts = line.split(';').map(str::trim);
        let (name, value) = parts.next().unwrap().split_once('=').unwrap();
        SetCookie {
            name: name.to_owned(),
            value: value.to_owned(),
            attributes: parts.map(str::to_owned).collect(),
        }
    }

    pub(super) fn has(&self, attribute: &str) -> bool {
        self.attributes
            .iter()
            .any(|a| a.eq_ignore_ascii_case(attribute))
    }

    pub(super) fn attribute(&self, name: &str) -> Option<String> {
        self.attributes.iter().find_map(|a| {
            let (key, value) = a.split_once('=')?;
            key.eq_ignore_ascii_case(name).then(|| value.to_owned())
        })
    }
}

pub(super) fn cookie_named(resp: &Response, name: &str) -> SetCookie {
    set_cookies(resp)
        .iter()
        .map(|line| SetCookie::parse(line))
        .find(|cookie| cookie.name == name)
        .unwrap()
}

pub(super) async fn body_bytes(resp: Response) -> Vec<u8> {
    axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap()
        .to_vec()
}

pub(super) async fn body_json(resp: Response) -> Value {
    serde_json::from_slice(&body_bytes(resp).await).unwrap()
}

/// The JSON of a reply, `null` when the reply has no body (a 204, a 405).
pub(super) async fn body_json_or_null(resp: Response) -> Value {
    let bytes = body_bytes(resp).await;
    if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap()
    }
}

pub(super) fn ctx() -> litellm_app::auth::RequestContext {
    litellm_app::auth::RequestContext {
        peer: std::net::IpAddr::from([10, 0, 0, 2]),
        client_ip: std::net::IpAddr::from([203, 0, 113, 9]),
        route: "/test".to_owned(),
        trusted_peer: false,
        identity_headers: std::collections::BTreeMap::new(),
        method: "GET".to_owned(),
        webhook_headers: std::collections::BTreeMap::new(),
    }
}
