//! SSO login orchestration: identity links, just-in-time users, invitations, role sync,
//! organization policy and license limits (plan Task 19; design §8.21.4–§8.21.6, §8.17.9, D38)
//! over PostgreSQL and Redis. `VerifiedAssertion` is the value the protocol layer hands over, so
//! the cases build it from its fields.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::sync::Arc;

use futures_util::future::join_all;
use jiff::{SignedDuration, Timestamp};
use litellm_app::UlidGen;
use litellm_app::auth::{AuthError, RequestContext};
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::login::{LoginFailure, LoginOrchestrator, NoSsoWebhook};
use litellm_app::identity::sessions::{IssuedSession, Sessions};
use litellm_app::license::{GateCounters, LicenseEvaluator, LicenseHandle, LicenseService};
use litellm_domain::authz::{Role, RoleGrant, RoleScope};
use litellm_domain::identity::login::{LoginDenied, OrgAuthPolicy, VerifiedAssertion};
use litellm_domain::identity::mapping::{MappingMatch, MappingTarget, RoleSync};
use litellm_domain::identity::provider::{ProviderKind, SsoWebhookConfig};
use litellm_domain::identity::webhook::SsoWebhookResponse;
use litellm_domain::ids::{
    EventId, IdentityProviderId, LicenseId, OrgId, RoleMappingId, TeamId, UserId,
};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_identity::HttpWebhookClient;
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_redis::{KeySpace, RedisSessionStore};
use litellm_license_signer::sign_license;
use litellm_ports::identity::{
    IdentityRepo, IdpError, MappingRow, NewProvider, ProviderDraft, ProviderMode, ProviderRow,
    SsoWebhookClient,
};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_test_suite::license_keys::TestKeys;
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::webhook_peer::{Reply, WebhookPeer};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use ulid::Ulid;

use super::faults::{FlakyLogin, LoginSwitches};
use crate::app::keys::{Fx, TestClock, fixture};
use crate::infra_identity::webhook::{Redirected, SECRET, StaticSecrets, loopback_policy};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

const DAY: SignedDuration = SignedDuration::from_hours(24);

pub(super) type Sess = Sessions<PgLoginRepo, RedisSessionStore, TestClock, PgIdentityRepo>;
pub(super) type Orchestrator<W> =
    LoginOrchestrator<PgLoginRepo, RedisSessionStore, TestClock, PgIdentityRepo, UlidGen, W>;
pub(super) type Outcome = Result<IssuedSession, LoginFailure>;

pub(super) fn ctx() -> RequestContext {
    RequestContext {
        peer: IpAddr::from([10, 0, 0, 2]),
        client_ip: IpAddr::from([203, 0, 113, 9]),
        route: "/auth/v1/oidc/callback".to_owned(),
        trusted_peer: false,
        identity_headers: BTreeMap::new(),
        method: "POST".to_owned(),
        webhook_headers: BTreeMap::new(),
    }
}

pub(super) fn audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

pub(super) fn assertion(
    provider: IdentityProviderId,
    subject: &str,
    email: &str,
    verified: bool,
    groups: &[&str],
) -> VerifiedAssertion {
    VerifiedAssertion {
        provider,
        subject: subject.to_owned(),
        email: Some(email.to_owned()),
        email_verified: Some(verified),
        tenant: None,
        display_name: None,
        groups: groups.iter().map(|g| (*g).to_owned()).collect(),
        claims: BTreeMap::new(),
    }
}

pub(super) fn oidc_config(extra: Value) -> Value {
    let mut config = json!({
        "template": "generic", "issuer": "https://idp.example.test", "client_id": "cid",
        "scopes": ["openid", "email"], "email_trust": "verified_claim",
    });
    if let (Some(base), Some(more)) = (config.as_object_mut(), extra.as_object()) {
        base.extend(more.clone());
    }
    config
}

pub(super) fn denied(reason: LoginDenied) -> LoginFailure {
    LoginFailure::Denied(reason)
}

struct Groups(Vec<String>);

impl SsoWebhookClient for Groups {
    async fn hmac_key(&self, _p: &ProviderRow) -> Result<SecretValue, IdpError> {
        Ok(SecretValue::new("webhook-signing-key"))
    }

    async fn enrich(
        &self,
        _p: &ProviderRow,
        _cfg: &SsoWebhookConfig,
        hmac: &SecretValue,
        _assertion: &VerifiedAssertion,
    ) -> Result<SsoWebhookResponse, IdpError> {
        assert_eq!(hmac.expose(), "webhook-signing-key");
        Ok(SsoWebhookResponse {
            display_name: None,
            groups: self.0.clone(),
        })
    }
}

pub(super) struct Rig<W> {
    pub(super) fx: Fx,
    pub(super) _redis: TestRedis,
    pub(super) repo: PgIdentityRepo,
    pub(super) directory: IdentityDirectory<PgIdentityRepo>,
    pub(super) sessions: Arc<Sess>,
    pub(super) login: Orchestrator<W>,
    pub(super) keys: TestKeys,
    pub(super) service: LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>,
    pub(super) evaluator: LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>,
    pub(super) license: LicenseHandle,
}

impl<W: SsoWebhookClient> Rig<W> {
    pub(super) async fn new(case: &str, webhook: W) -> Rig<W> {
        let fx = fixture(case).await;
        let redis = TestRedis::new(case).unwrap();
        let repo = PgIdentityRepo::new(&fx.h.pools);
        let logins = PgLoginRepo::new(&fx.h.pools);
        let directory = IdentityDirectory::load(repo.clone()).await.unwrap();
        let client = connect(&redis).await;
        let sessions = Arc::new(Sessions::new(
            Arc::new(logins),
            RedisSessionStore::new(client, KeySpace::new(redis.prefix())),
            directory.clone(),
            fx.clock.clone(),
        ));
        let keys = TestKeys::load().unwrap();
        let license_repo = PgLicenseRepo::new(&fx.h.pools, Arc::new(UlidGen));
        let (handle, writer) = LicenseHandle::new();
        let verifier = || Ed25519Verifier::new(keys.trusted().unwrap());
        let evaluator = LicenseEvaluator::new(license_repo.clone(), verifier(), writer);
        let service = LicenseService::new(
            license_repo,
            verifier(),
            handle.clone(),
            Arc::new(GateCounters::default()),
            UlidGen,
        );
        let login = LoginOrchestrator::new(Arc::clone(&sessions), handle.clone(), UlidGen, webhook);
        Rig {
            fx,
            _redis: redis,
            repo,
            directory,
            sessions,
            login,
            keys,
            service,
            evaluator,
            license: handle,
        }
    }

    pub(super) fn org(&self) -> OrgId {
        self.fx.org
    }

    pub(super) fn team(&self) -> TeamId {
        self.fx.team
    }

    pub(super) async fn provider(
        &self,
        owner: Option<OrgId>,
        kind: ProviderKind,
        config: Value,
        max_role: Role,
    ) -> IdentityProviderId {
        self.provider_as(
            IdentityProviderId::new(Ulid::new()),
            owner,
            kind,
            config,
            max_role,
        )
        .await
    }

    pub(super) async fn provider_as(
        &self,
        id: IdentityProviderId,
        owner: Option<OrgId>,
        kind: ProviderKind,
        config: Value,
        max_role: Role,
    ) -> IdentityProviderId {
        let draft = ProviderDraft {
            owner_org: owner,
            name: format!("provider-{id}"),
            kind,
            enabled: true,
            mode: ProviderMode::Active,
            config,
            credential_id: None,
            aux_credential_id: None,
            max_role,
            role_sync: RoleSync::Sync,
            jit_enabled: true,
        };
        let new = NewProvider {
            id,
            draft,
            created_by_user: None,
            created_by_role: Some(Role::PlatformAdmin),
        };
        self.repo
            .create_provider(&audit(), &new, None)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
        id
    }

    pub(super) async fn platform_oidc(&self) -> IdentityProviderId {
        self.provider(
            None,
            ProviderKind::Oidc,
            oidc_config(json!({})),
            Role::OrgAdmin,
        )
        .await
    }

    pub(super) async fn org_oidc(&self, extra: Value, max_role: Role) -> IdentityProviderId {
        self.provider(
            Some(self.org()),
            ProviderKind::Oidc,
            oidc_config(extra),
            max_role,
        )
        .await
    }

    pub(super) async fn map(
        &self,
        provider: IdentityProviderId,
        group: &str,
        target: MappingTarget,
        confirm: bool,
    ) {
        let row = MappingRow {
            id: RoleMappingId::new(Ulid::new()),
            provider_id: provider,
            match_: MappingMatch::Group(group.to_owned()),
            target,
            confirm_platform_role: confirm,
            created_by_user: None,
        };
        self.repo
            .create_mapping(&audit(), &row, None)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
    }

    pub(super) async fn verify_domain(&self, domain: &str, org: OrgId) {
        sqlx::query!(
            "INSERT INTO org_email_domains (id, domain, org_id, status, challenge_token)
             VALUES ($1, $2, $3, 'verified', 'token')",
            to_uuid(Ulid::new()),
            domain,
            to_uuid(org.ulid())
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    pub(super) async fn pending_domain(&self, domain: &str, org: OrgId) {
        sqlx::query!(
            "INSERT INTO org_email_domains (id, domain, org_id, status, challenge_token)
             VALUES ($1, $2, $3, 'pending', 'token')",
            to_uuid(Ulid::new()),
            domain,
            to_uuid(org.ulid())
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    /// Links `user` to `provider` under `subject`.
    pub(super) async fn link(&self, user: UserId, provider: IdentityProviderId, subject: &str) {
        sqlx::query!(
            "INSERT INTO user_identities (id, user_id, provider_id, subject, channel, linked_by)
             VALUES ($1, $2, $3, $4, 'platform_oidc', 'test')",
            to_uuid(Ulid::new()),
            to_uuid(user.ulid()),
            to_uuid(provider.ulid()),
            subject
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    pub(super) async fn complete(&self, a: VerifiedAssertion) -> Outcome {
        self.login.complete(a, &ctx()).await
    }

    pub(super) async fn ok(&self, a: VerifiedAssertion) -> IssuedSession {
        self.complete(a).await.unwrap()
    }

    pub(super) async fn authenticate(
        &self,
        s: &IssuedSession,
    ) -> Result<Vec<RoleGrant>, AuthError> {
        self.sessions
            .authenticate(&s.session_id, None, None, false, &ctx())
            .await
            .map(|actor| actor.subject.grants)
    }

    pub(super) async fn user_id(&self, email: &str) -> UserId {
        let id = sqlx::query_scalar!(
            "SELECT id FROM users WHERE lower(email) = $1 AND deleted_at IS NULL",
            email
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        UserId::new(Ulid::from(id))
    }

    pub(super) async fn users(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM users WHERE deleted_at IS NULL"#)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    pub(super) async fn identities(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM user_identities"#)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    pub(super) async fn usage(&self, name: &str) -> i64 {
        sqlx::query_scalar!("SELECT value FROM license_usage WHERE name = $1", name)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    pub(super) async fn license_events(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_outbox WHERE kind = 'license'"#)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    pub(super) async fn audits(&self, action: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1"#,
            action
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    pub(super) async fn memberships(&self, user: UserId) -> Vec<(String, Option<Ulid>, bool)> {
        sqlx::query!(
            r#"SELECT role, team_id, (granted_by_provider_id IS NOT NULL) AS "by_provider!"
                 FROM memberships WHERE user_id = $1 ORDER BY id"#,
            to_uuid(user.ulid())
        )
        .fetch_all(&self.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|m| (m.role, m.team_id.map(Ulid::from), m.by_provider))
        .collect()
    }

    pub(super) async fn platform_role(&self, user: UserId) -> Option<String> {
        sqlx::query_scalar!(
            "SELECT platform_role FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    pub(super) async fn pg_now(&self) -> Timestamp {
        let us = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "us!""#
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        ts_from_micros(us).unwrap()
    }

    pub(super) async fn grant(&self, features: &[&str], limits: Value) -> LicenseId {
        let now = self.pg_now().await;
        let id = LicenseId::new(Ulid::new());
        let key = self.keys.key("lic-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "license_id": id.to_string(),
            "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
            "issued_at": (now - DAY).to_string(),
            "not_before": (now - DAY * 200).to_string(),
            "expires_at": (now + DAY * 100).to_string(),
            "grace_days": 14,
            "features": features,
            "limits": limits,
        }))
        .unwrap();
        let envelope = sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap();
        self.service
            .import(&self.fx.h.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        self.evaluator.evaluate_once().await.unwrap();
        id
    }
}

pub(super) async fn rig(case: &str) -> Rig<NoSsoWebhook> {
    Rig::new(case, NoSsoWebhook).await
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn existing_link_logs_in_without_email_lookup() {
    bounded(async {
        let rig = rig("login_existing_link").await;
        let provider = rig.platform_oidc().await;
        let first = rig
            .ok(assertion(
                provider,
                "sub-1",
                "alice@example.test",
                true,
                &[],
            ))
            .await;
        let alice = rig.user_id("alice@example.test").await;
        let users = rig.users().await;

        let again = rig
            .ok(assertion(
                provider,
                "sub-1",
                "renamed@example.test",
                false,
                &[],
            ))
            .await;
        let without_email = VerifiedAssertion {
            email: None,
            email_verified: None,
            ..assertion(provider, "sub-1", "", true, &[])
        };
        let third = rig.ok(without_email).await;

        assert_eq!(
            rig.users().await,
            users,
            "no user is created or matched by e-mail"
        );
        assert_eq!(rig.identities().await, 1);
        assert!(rig.authenticate(&first).await.is_ok());
        assert!(rig.authenticate(&again).await.is_ok());
        assert!(rig.authenticate(&third).await.is_ok());
        let stored = sqlx::query_scalar!(
            "SELECT email FROM users WHERE id = $1",
            to_uuid(alice.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            stored, "alice@example.test",
            "the assertion never rewrites the user"
        );
        let stamped = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM user_identities WHERE last_login_at IS NOT NULL"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(stamped, 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn platform_jit_creates_roleless_user() {
    bounded(async {
        let rig = rig("login_platform_jit").await;
        let provider = rig.platform_oidc().await;

        let session = rig
            .ok(assertion(
                provider,
                "sub-1",
                "  Alice@Example.Test ",
                true,
                &["eng"],
            ))
            .await;

        let alice = rig.user_id("alice@example.test").await;
        assert_eq!(rig.platform_role(alice).await, None);
        assert!(rig.memberships(alice).await.is_empty());
        assert_eq!(rig.authenticate(&session).await.unwrap(), Vec::new());
        let row = sqlx::query!(
            "SELECT home_org_id, managed_by_provider_id FROM users WHERE id = $1",
            to_uuid(alice.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(row.home_org_id, None);
        assert_eq!(row.managed_by_provider_id, Some(to_uuid(provider.ulid())));
        let channel = sqlx::query_scalar!(
            "SELECT channel FROM user_identities WHERE user_id = $1",
            to_uuid(alice.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(channel, "platform_oidc");
        assert_eq!(rig.audits("identity.login_jit").await, 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_jit_requires_verified_domain_and_trusted_email() {
    bounded(async {
        let rig = rig("login_org_jit").await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        let other = rig.fx.h.org("other").await;
        rig.pending_domain("acme.test", rig.org()).await;
        rig.verify_domain("other.test", other).await;
        let users = rig.users().await;

        let pending = rig
            .complete(assertion(provider, "s1", "a@acme.test", true, &[]))
            .await;
        let foreign = rig
            .complete(assertion(provider, "s2", "b@other.test", true, &[]))
            .await;

        assert_eq!(pending, Err(denied(LoginDenied::NotProvisioned)));
        assert_eq!(
            foreign,
            Err(denied(LoginDenied::NotProvisioned)),
            "a domain another organization verified is not this organization's"
        );
        assert_eq!(rig.users().await, users);

        sqlx::query!("UPDATE org_email_domains SET status = 'verified' WHERE domain = 'acme.test'")
            .execute(&rig.fx.h.pool)
            .await
            .unwrap();
        let untrusted = rig
            .complete(assertion(provider, "s1", "a@acme.test", false, &[]))
            .await;
        assert_eq!(untrusted, Err(denied(LoginDenied::EmailUntrusted)));
        assert_eq!(rig.users().await, users);

        rig.ok(assertion(provider, "s1", "a@acme.test", true, &[]))
            .await;

        let a = rig.user_id("a@acme.test").await;
        let home = sqlx::query_scalar!(
            "SELECT home_org_id FROM users WHERE id = $1",
            to_uuid(a.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(home, Some(to_uuid(rig.org().ulid())));
        assert_eq!(rig.usage("idp_users").await, 1);
        assert_eq!(rig.users().await, users + 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn same_email_from_second_provider_is_not_linked() {
    bounded(async {
        let rig = rig("login_same_email").await;
        let first = rig.platform_oidc().await;
        let second = rig.platform_oidc().await;
        rig.ok(assertion(first, "sub-1", "alice@example.test", true, &[]))
            .await;
        let alice = rig.user_id("alice@example.test").await;
        let (users, identities) = (rig.users().await, rig.identities().await);

        let clash = rig
            .complete(assertion(second, "other-sub", "ALICE@example.test", true, &[]))
            .await;

        assert_eq!(clash, Err(LoginFailure::EmailInUse));
        assert_eq!(rig.users().await, users);
        assert_eq!(rig.identities().await, identities);
        let linked = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM user_identities WHERE user_id = $1 AND provider_id = $2"#,
            to_uuid(alice.ulid()),
            to_uuid(second.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(linked, 0, "the second provider never gets a link to alice");

        sqlx::query!("UPDATE identity_providers SET jit_enabled = false WHERE id = $1", to_uuid(second.ulid()))
            .execute(&rig.fx.h.pool)
            .await
            .unwrap();
        rig.directory.reload().await.unwrap();
        let closed = rig
            .complete(assertion(second, "other-sub", "alice@example.test", true, &[]))
            .await;
        assert_eq!(closed, Err(denied(LoginDenied::NotProvisioned)));
        assert_eq!(rig.identities().await, identities);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrent_first_logins_create_one_user_and_one_link() {
    bounded(async {
        let rig = rig("login_first_race").await;
        let provider = rig.platform_oidc().await;
        let users = rig.users().await;
        let counted = rig.usage("users").await;

        let results = join_all((0..4).map(|_| {
            rig.complete(assertion(
                provider,
                "sub-1",
                "frank@example.test",
                true,
                &[],
            ))
        }))
        .await;

        assert!(results.iter().all(Result::is_ok), "{results:?}");
        assert_eq!(rig.users().await, users + 1);
        assert_eq!(rig.identities().await, 1);
        assert_eq!(
            rig.usage("users").await,
            counted + 1,
            "the counter moves once"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn role_downgrade_by_sync_invalidates_sessions() {
    bounded(async {
        let rig = rig("login_downgrade").await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        rig.verify_domain("acme.test", rig.org()).await;
        rig.map(
            provider,
            "admins",
            MappingTarget::Org(rig.org(), Role::OrgAdmin),
            false,
        )
        .await;
        rig.map(
            provider,
            "devs",
            MappingTarget::Team(rig.org(), rig.team(), Role::Member),
            false,
        )
        .await;
        let before = rig
            .ok(assertion(
                provider,
                "s1",
                "gina@acme.test",
                true,
                &["admins"],
            ))
            .await;
        let gina = rig.user_id("gina@acme.test").await;
        let extra = rig.fx.h.team(rig.org(), "extra").await;
        rig.fx
            .h
            .member(gina, rig.org(), Some(extra), Role::Viewer)
            .await;
        let granted = rig.authenticate(&before).await.unwrap();
        assert!(granted.contains(&RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(rig.org())
        }));

        let after = rig
            .ok(assertion(provider, "s1", "gina@acme.test", true, &["devs"]))
            .await;

        assert_eq!(
            rig.authenticate(&before).await,
            Err(AuthError::Unauthenticated)
        );
        let grants = rig.authenticate(&after).await.unwrap();
        assert!(!grants.iter().any(|g| g.role == Role::OrgAdmin));
        assert!(grants.contains(&RoleGrant {
            role: Role::Member,
            scope: RoleScope::Team(rig.team())
        }));
        assert!(
            grants.contains(&RoleGrant {
                role: Role::Viewer,
                scope: RoleScope::Team(extra)
            }),
            "a manual membership is not the provider's to remove"
        );
        let rows = rig.memberships(gina).await;
        assert_eq!(rows.len(), 2, "{rows:?}");
        assert!(rows.contains(&("viewer".to_owned(), Some(extra.ulid()), false)));
        assert_eq!(rig.audits("identity.role_sync").await, 2);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sync_cannot_remove_last_platform_admin() {
    bounded(async {
        let rig = rig("login_last_admin").await;
        let provider = rig
            .provider(
                None,
                ProviderKind::Oidc,
                oidc_config(json!({})),
                Role::PlatformAdmin,
            )
            .await;
        rig.map(
            provider,
            "root",
            MappingTarget::Platform(Role::PlatformAdmin),
            true,
        )
        .await;
        let first = rig
            .ok(assertion(
                provider,
                "s1",
                "hank@example.test",
                true,
                &["root"],
            ))
            .await;
        let hank = rig.user_id("hank@example.test").await;
        assert_eq!(
            rig.platform_role(hank).await.as_deref(),
            Some("platform_admin")
        );
        assert!(rig.authenticate(&first).await.is_ok());

        let refused = rig
            .complete(assertion(provider, "s1", "hank@example.test", true, &[]))
            .await;

        assert_eq!(refused, Err(LoginFailure::LastPlatformAdmin));
        assert_eq!(
            rig.platform_role(hank).await.as_deref(),
            Some("platform_admin")
        );
        assert!(
            rig.authenticate(&first).await.is_ok(),
            "nothing was written"
        );
        let alerts = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox WHERE kind = 'identity'"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(alerts, 1);

        sqlx::query!(
            "UPDATE users SET password_hash = 'local-credential' WHERE email = 'root@example.test'"
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let allowed = rig
            .ok(assertion(provider, "s1", "hank@example.test", true, &[]))
            .await;

        assert_eq!(rig.platform_role(hank).await, None);
        assert_eq!(
            rig.authenticate(&first).await,
            Err(AuthError::Unauthenticated)
        );
        assert!(rig.authenticate(&allowed).await.is_ok());
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn manual_platform_role_is_never_touched_by_sync() {
    bounded(async {
        let rig = rig("login_manual_platform_role").await;
        let provider = rig
            .provider(
                None,
                ProviderKind::Oidc,
                oidc_config(json!({})),
                Role::PlatformAdmin,
            )
            .await;
        rig.map(
            provider,
            "root",
            MappingTarget::Platform(Role::PlatformAdmin),
            true,
        )
        .await;
        let manual = rig
            .fx
            .h
            .user("ivy@example.test", Some(Role::PlatformViewer))
            .await;
        rig.link(manual, provider, "s1").await;

        rig.ok(assertion(
            provider,
            "s1",
            "ivy@example.test",
            true,
            &["root"],
        ))
        .await;

        assert_eq!(
            rig.platform_role(manual).await.as_deref(),
            Some("platform_viewer"),
            "a manual platform role is not overwritten"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn mapping_above_provider_max_role_is_not_applied() {
    bounded(async {
        let rig = rig("login_max_role").await;
        let provider = rig.org_oidc(json!({}), Role::TeamAdmin).await;
        rig.verify_domain("acme.test", rig.org()).await;
        rig.map(
            provider,
            "admins",
            MappingTarget::Org(rig.org(), Role::OrgAdmin),
            false,
        )
        .await;
        rig.map(
            provider,
            "devs",
            MappingTarget::Team(rig.org(), rig.team(), Role::Member),
            false,
        )
        .await;

        rig.ok(assertion(
            provider,
            "s1",
            "jack@acme.test",
            true,
            &["admins", "devs"],
        ))
        .await;

        let jack = rig.user_id("jack@acme.test").await;
        assert_eq!(
            rig.memberships(jack).await,
            vec![("member".to_owned(), Some(rig.team().ulid()), true)]
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn controlled_jit_hits_license_limit() {
    bounded(async {
        let rig = rig("login_license_limit").await;
        rig.grant(&["org_idp"], json!({"max_idp_users": 1})).await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        rig.verify_domain("acme.test", rig.org()).await;
        rig.ok(assertion(provider, "s1", "kim@acme.test", true, &[]))
            .await;
        let (users, identities) = (rig.users().await, rig.identities().await);
        assert_eq!(rig.usage("idp_users").await, 1);

        let over = rig
            .complete(assertion(provider, "s2", "lee@acme.test", true, &[]))
            .await;

        assert_eq!(over, Err(LoginFailure::LicenseLimit));
        assert_eq!(rig.users().await, users, "no user row");
        assert_eq!(rig.identities().await, identities, "no link row");
        assert_eq!(rig.usage("idp_users").await, 1);

        let kim_again = rig
            .complete(assertion(provider, "s1", "kim@acme.test", true, &[]))
            .await;
        assert!(
            kim_again.is_ok(),
            "an existing user keeps logging in at the limit"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn required_groups_and_allowed_domains_enforced() {
    bounded(async {
        let rig = rig("login_admission").await;
        let provider = rig
            .provider(
                None,
                ProviderKind::Oidc,
                oidc_config(
                    json!({"allowed_email_domains": ["acme.test"], "required_groups": ["staff"]}),
                ),
                Role::OrgAdmin,
            )
            .await;
        let users = rig.users().await;

        let no_group = rig
            .complete(assertion(provider, "s1", "a@acme.test", true, &["guests"]))
            .await;
        let wrong_domain = rig
            .complete(assertion(provider, "s2", "b@evil.test", true, &["staff"]))
            .await;
        let unverified = rig
            .complete(assertion(provider, "s3", "c@acme.test", false, &["staff"]))
            .await;

        assert_eq!(no_group, Err(denied(LoginDenied::MissingRequiredGroup)));
        assert_eq!(wrong_domain, Err(denied(LoginDenied::DomainNotAllowed)));
        assert_eq!(unverified, Err(denied(LoginDenied::EmailUntrusted)));
        assert_eq!(rig.users().await, users);

        rig.ok(assertion(provider, "s1", "a@acme.test", true, &["staff"]))
            .await;
        assert_eq!(rig.users().await, users + 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn organization_policy_and_status_gate_existing_users() {
    bounded(async {
        let rig = rig("login_policy").await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        let other = rig.platform_oidc().await;
        rig.verify_domain("acme.test", rig.org()).await;
        rig.ok(assertion(provider, "s1", "mia@acme.test", true, &[]))
            .await;
        let mia = rig.user_id("mia@acme.test").await;

        let policy = OrgAuthPolicy {
            sso_enforced: true,
            allowed_providers: vec![other],
        };
        rig.repo
            .put_auth_policy(&audit(), rig.org(), &policy)
            .await
            .unwrap();
        rig.directory.reload().await.unwrap();
        let wrong_provider = rig
            .complete(assertion(provider, "s1", "mia@acme.test", true, &[]))
            .await;
        assert_eq!(
            wrong_provider,
            Err(denied(LoginDenied::PolicyRequiresOtherProvider))
        );

        rig.repo
            .put_auth_policy(&audit(), rig.org(), &OrgAuthPolicy::default())
            .await
            .unwrap();
        rig.directory.reload().await.unwrap();
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(mia.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let disabled = rig
            .complete(assertion(provider, "s1", "mia@acme.test", true, &[]))
            .await;
        assert_eq!(disabled, Err(denied(LoginDenied::Disabled)));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn configured_sso_webhook_without_client_fails_closed() {
    bounded(async {
        let rig = rig("login_webhook_closed").await;
        let provider = rig.platform_oidc().await;
        rig.provider(
            None,
            ProviderKind::CustomSsoWebhook,
            json!({"url": "https://hook.example.test/sso"}),
            Role::Member,
        )
        .await;
        let users = rig.users().await;

        let unlicensed = rig
            .complete(assertion(provider, "s1", "nora@example.test", true, &[]))
            .await;
        rig.grant(&["custom_sso_webhook"], json!({})).await;
        let unregistered = rig
            .complete(assertion(provider, "s1", "nora@example.test", true, &[]))
            .await;

        assert_eq!(unlicensed, Err(LoginFailure::WebhookFailed));
        assert_eq!(unregistered, Err(LoginFailure::WebhookFailed));
        assert_eq!(rig.users().await, users);
        assert_eq!(rig.identities().await, 0);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sso_webhook_selects_groups_only_through_mappings() {
    bounded(async {
        let rig = Rig::new(
            "login_webhook_groups",
            Groups(vec!["admins".to_owned(), "unmapped".to_owned()]),
        )
        .await;
        rig.grant(&["custom_sso_webhook"], json!({})).await;
        rig.provider(
            None,
            ProviderKind::CustomSsoWebhook,
            json!({"url": "https://hook.example.test/sso"}),
            Role::Member,
        )
        .await;
        let provider = rig.platform_oidc().await;
        rig.map(
            provider,
            "admins",
            MappingTarget::Org(rig.org(), Role::OrgAdmin),
            false,
        )
        .await;

        rig.ok(assertion(provider, "s1", "omar@example.test", true, &[]))
            .await;

        let omar = rig.user_id("omar@example.test").await;
        assert_eq!(
            rig.memberships(omar).await,
            vec![("org_admin".to_owned(), None, true)]
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn custom_sso_webhook_only_selects_mapped_groups() {
    bounded(async {
        let peer = WebhookPeer::start(SECRET, |_| {
            Reply::Signed(
                json!({"display_name": "  Omar\u{0007} O  ", "groups": ["admins", "unmapped"]})
                    .to_string(),
            )
        })
        .await
        .unwrap();
        let client = Redirected::new(
            HttpWebhookClient::with_policy(
                &HttpClients::new(HttpConfig::default()).unwrap(),
                loopback_policy(),
                StaticSecrets(SECRET),
            ),
            peer.url(),
        );
        let rig = Rig::new("login_webhook_http", client).await;
        rig.provider(
            None,
            ProviderKind::CustomSsoWebhook,
            json!({"url": "https://hook.example.test/sso"}),
            Role::Member,
        )
        .await;
        let provider = rig.platform_oidc().await;
        rig.map(
            provider,
            "admins",
            MappingTarget::Org(rig.org(), Role::OrgAdmin),
            false,
        )
        .await;
        let users = rig.users().await;

        let unlicensed = rig
            .complete(assertion(provider, "s1", "omar@example.test", true, &[]))
            .await;
        assert_eq!(unlicensed, Err(LoginFailure::WebhookFailed));
        assert_eq!(rig.users().await, users, "a blocked login creates nobody");
        assert!(
            peer.calls().is_empty(),
            "an unlicensed webhook is not called"
        );

        rig.grant(&["custom_sso_webhook"], json!({})).await;
        rig.ok(assertion(
            provider,
            "s1",
            "omar@example.test",
            true,
            &["staff"],
        ))
        .await;

        let omar = rig.user_id("omar@example.test").await;
        assert_eq!(
            rig.memberships(omar).await,
            vec![("org_admin".to_owned(), None, true)],
            "the mapped group took effect and the unmapped one did not"
        );
        let stored = sqlx::query_scalar!(
            "SELECT display_name FROM users WHERE id = $1",
            to_uuid(omar.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            stored.as_deref(),
            Some("Omar O"),
            "control characters and padding are removed"
        );
        let calls = peer.calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].signature_valid);
        assert_eq!(calls[0].json["subject"], "s1");
        assert_eq!(calls[0].json["groups"], json!(["staff"]));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unknown_or_disabled_provider_is_not_provisioned() {
    bounded(async {
        let rig = rig("login_unknown_provider").await;
        let provider = rig.platform_oidc().await;
        sqlx::query!(
            "UPDATE identity_providers SET enabled = false WHERE id = $1",
            to_uuid(provider.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        rig.directory.reload().await.unwrap();

        let disabled = rig
            .complete(assertion(provider, "s1", "pia@example.test", true, &[]))
            .await;
        let unknown = rig
            .complete(assertion(
                IdentityProviderId::new(Ulid::new()),
                "s1",
                "pia@example.test",
                true,
                &[],
            ))
            .await;

        assert_eq!(disabled, Err(denied(LoginDenied::NotProvisioned)));
        assert_eq!(unknown, Err(denied(LoginDenied::NotProvisioned)));
        assert_eq!(rig.identities().await, 0);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn untrusted_email_never_takes_a_users_email() {
    bounded(async {
        let rig = rig("login_untrusted_email").await;
        let provider = rig.platform_oidc().await;
        let bob = rig.fx.h.user("bob@example.test", None).await;
        let users = rig.users().await;

        let squat = rig
            .ok(assertion(
                provider,
                "attacker",
                "Bob@Example.test",
                false,
                &[],
            ))
            .await;
        let squat_dana = rig
            .ok(assertion(
                provider,
                "attacker-2",
                "dana@example.test",
                false,
                &[],
            ))
            .await;

        assert_eq!(rig.users().await, users + 2);
        assert!(rig.authenticate(&squat).await.unwrap().is_empty());
        assert!(rig.authenticate(&squat_dana).await.unwrap().is_empty());
        let placeholders = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM users WHERE email LIKE '%@jit.invalid'"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(placeholders, 2, "the asserted e-mails are not stored");
        assert!(
            rig.memberships(bob).await.is_empty(),
            "the invitation is untouched"
        );
        let accepted = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM invitations WHERE accepted_at IS NOT NULL"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(accepted, 0);

        let owner = rig
            .complete(assertion(
                provider,
                "bob-sub",
                "bob@example.test",
                true,
                &[],
            ))
            .await;
        assert_eq!(
            owner,
            Err(LoginFailure::EmailInUse),
            "an address is never linked to an existing user by e-mail"
        );
        let dana = rig
            .ok(assertion(
                provider,
                "dana-sub",
                "dana@example.test",
                true,
                &[],
            ))
            .await;

        assert!(rig.authenticate(&dana).await.is_ok());
        assert!(rig.memberships(bob).await.is_empty());
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn soft_limit_login_succeeds_and_records_the_overage() {
    bounded(async {
        let rig = rig("login_soft_limit").await;
        let provider = rig.platform_oidc().await;
        let counted = rig.usage("users").await;
        rig.grant(&[], json!({"max_users": counted})).await;
        let audits = rig.audits("license.limit_exceeded").await;
        let alerts = rig.license_events().await;

        rig.ok(assertion(provider, "s1", "zoe@example.test", true, &[]))
            .await;

        assert_eq!(rig.audits("license.limit_exceeded").await, audits + 1);
        assert_eq!(rig.license_events().await, alerts + 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn shadow_sso_webhook_is_not_called_and_enriches_nothing() {
    bounded(async {
        let peer = WebhookPeer::start(SECRET, |_| {
            Reply::Signed(json!({"display_name": "Shadow Name", "groups": ["admins"]}).to_string())
        })
        .await
        .unwrap();
        let client = Redirected::new(
            HttpWebhookClient::with_policy(
                &HttpClients::new(HttpConfig::default()).unwrap(),
                loopback_policy(),
                StaticSecrets(SECRET),
            ),
            peer.url(),
        );
        let rig = Rig::new("login_webhook_shadow", client).await;
        let hook = rig
            .provider(
                None,
                ProviderKind::CustomSsoWebhook,
                json!({"url": "https://hook.example.test/sso"}),
                Role::Member,
            )
            .await;
        sqlx::query!(
            "UPDATE identity_providers SET mode = 'shadow' WHERE id = $1",
            to_uuid(hook.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        rig.directory.reload().await.unwrap();
        let provider = rig.platform_oidc().await;
        rig.map(
            provider,
            "admins",
            MappingTarget::Org(rig.org(), Role::OrgAdmin),
            false,
        )
        .await;
        rig.grant(&["custom_sso_webhook"], json!({})).await;

        rig.ok(assertion(provider, "s1", "sam@example.test", true, &[]))
            .await;

        let sam = rig.user_id("sam@example.test").await;
        assert!(rig.memberships(sam).await.is_empty(), "no group was added");
        assert!(peer.calls().is_empty(), "a shadow webhook is not called");
    })
    .await;
}

impl<W: SsoWebhookClient> Rig<W> {
    /// Inserts a pending invitation the way `invite` stores it. `seconds` is the time left until
    /// it expires, negative for one that already expired.
    pub(super) async fn invite(
        &self,
        email: &str,
        org: OrgId,
        team: Option<TeamId>,
        role: &str,
        seconds: i64,
    ) -> Ulid {
        let id = Ulid::new();
        let token_hash = Sha256::digest(id.to_string()).to_vec();
        sqlx::query!(
            "INSERT INTO invitations (id, org_id, team_id, email, role, token_sha256, expires_at, created_by)
             VALUES ($1, $2, $3, $4, $5, $6, now() + $7::bigint * interval '1 second', 'test')",
            to_uuid(id),
            to_uuid(org.ulid()),
            team.map(|t| to_uuid(t.ulid())),
            email,
            role,
            token_hash,
            seconds
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        id
    }

    pub(super) async fn revoke_invitation(&self, id: Ulid) {
        sqlx::query!(
            "UPDATE invitations SET revoked_at = now() WHERE id = $1",
            to_uuid(id)
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    pub(super) async fn accepted(&self, id: Ulid) -> bool {
        sqlx::query_scalar!(
            r#"SELECT accepted_at IS NOT NULL AS "accepted!" FROM invitations WHERE id = $1"#,
            to_uuid(id)
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    pub(super) async fn home_org(&self, user: UserId) -> Option<Ulid> {
        sqlx::query_scalar!(
            "SELECT home_org_id FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
        .map(Ulid::from)
    }

    pub(super) async fn user_id_by_subject(&self, subject: &str) -> UserId {
        let id = sqlx::query_scalar!(
            "SELECT user_id FROM user_identities WHERE subject = $1",
            subject
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        UserId::new(Ulid::from(id))
    }

    pub(super) async fn users_with_email(&self, email: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM users WHERE lower(email) = $1 AND deleted_at IS NULL"#,
            email
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn first_sso_login_of_an_invited_address_creates_the_invited_member() {
    bounded(async {
        let rig = rig("login_invited_first").await;
        rig.verify_domain("acme.test", rig.org()).await;
        let team = rig.team();
        let org_provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        let invitation = rig
            .invite(
                "new.member@acme.test",
                rig.org(),
                Some(team),
                "member",
                3600,
            )
            .await;
        let counted = rig.usage("users").await;
        let idp_counted = rig.usage("idp_users").await;
        let users = rig.users().await;

        let session = rig
            .ok(assertion(
                org_provider,
                "sub-new",
                "New.Member@Acme.test",
                true,
                &[],
            ))
            .await;

        let member = rig.user_id("new.member@acme.test").await;
        assert_eq!(rig.users().await, users + 1);
        assert!(rig.accepted(invitation).await, "the invitation is consumed");
        assert_eq!(rig.home_org(member).await, Some(rig.org().ulid()));
        assert_eq!(
            rig.memberships(member).await,
            vec![("member".to_owned(), Some(team.ulid()), false)],
            "the invited role, not provider-granted"
        );
        assert_eq!(rig.identities().await, 1, "the subject is linked");
        assert_eq!(rig.usage("users").await, counted + 1);
        assert_eq!(
            rig.usage("idp_users").await,
            idp_counted + 1,
            "an organization IdP user is a controlled user"
        );
        assert_eq!(rig.audits("identity.login_invited").await, 1);
        let grants = rig.authenticate(&session).await.unwrap();
        assert!(grants.contains(&RoleGrant {
            role: Role::Member,
            scope: RoleScope::Team(team)
        }));

        let again = rig
            .ok(assertion(
                org_provider,
                "sub-new",
                "other@acme.test",
                false,
                &[],
            ))
            .await;
        assert!(rig.authenticate(&again).await.is_ok());
        assert_eq!(
            rig.users().await,
            users + 1,
            "the second login links nothing new"
        );
        assert_eq!(rig.audits("identity.login_invited").await, 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn platform_idp_consumes_an_invitation_only_for_a_verified_domain_of_the_inviting_org() {
    bounded(async {
        let rig = rig("login_invited_platform").await;
        let provider = rig.platform_oidc().await;
        let invitation = rig
            .invite("lee@acme.test", rig.org(), None, "org_admin", 3600)
            .await;

        let unverified_domain = rig
            .ok(assertion(provider, "s-lee", "lee@acme.test", true, &[]))
            .await;
        let lee = rig.user_id("lee@acme.test").await;
        assert!(rig.authenticate(&unverified_domain).await.is_ok());
        assert!(
            !rig.accepted(invitation).await,
            "no verified domain, no match"
        );
        assert!(rig.memberships(lee).await.is_empty());
        assert_eq!(rig.home_org(lee).await, None);

        rig.pending_domain("beta.test", rig.org()).await;
        let pending = rig
            .invite("kim@beta.test", rig.org(), None, "org_admin", 3600)
            .await;
        rig.ok(assertion(provider, "s-kim", "kim@beta.test", true, &[]))
            .await;
        assert!(
            !rig.accepted(pending).await,
            "a pending claim does not vouch"
        );

        rig.verify_domain("gamma.test", rig.org()).await;
        let vouched = rig
            .invite("zoe@gamma.test", rig.org(), None, "org_admin", 3600)
            .await;
        rig.ok(assertion(provider, "s-zoe", "zoe@gamma.test", true, &[]))
            .await;
        let zoe = rig.user_id("zoe@gamma.test").await;
        assert!(rig.accepted(vouched).await);
        assert_eq!(rig.home_org(zoe).await, Some(rig.org().ulid()));
        assert_eq!(
            rig.memberships(zoe).await,
            vec![("org_admin".to_owned(), None, false)]
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_unverified_or_untrusted_email_never_consumes_an_invitation() {
    bounded(async {
        let rig = rig("login_invited_untrusted").await;
        let org_provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        let platform = rig.platform_oidc().await;
        rig.verify_domain("acme.test", rig.org()).await;
        let mut ids = Vec::new();
        for name in ["a", "b", "c", "d"] {
            ids.push(
                rig.invite(
                    &format!("{name}@acme.test"),
                    rig.org(),
                    None,
                    "org_admin",
                    3600,
                )
                .await,
            );
        }

        let denied_unverified = rig
            .complete(assertion(org_provider, "s-a", "a@acme.test", false, &[]))
            .await;
        let no_flag = VerifiedAssertion {
            email_verified: None,
            ..assertion(org_provider, "s-b", "b@acme.test", true, &[])
        };
        let denied_unknown = rig.complete(no_flag).await;
        let platform_unverified = rig
            .ok(assertion(platform, "s-c", "c@acme.test", false, &[]))
            .await;

        assert_eq!(denied_unverified, Err(denied(LoginDenied::EmailUntrusted)));
        assert_eq!(denied_unknown, Err(denied(LoginDenied::EmailUntrusted)));
        assert!(rig.authenticate(&platform_unverified).await.is_ok());
        for id in &ids {
            assert!(!rig.accepted(*id).await);
        }
        let c = rig.user_id_by_subject("s-c").await;
        assert!(
            rig.memberships(c).await.is_empty() && rig.home_org(c).await.is_none(),
            "the untrusted login got a role-less platform user, not the invitation"
        );
        assert_eq!(
            rig.users_with_email("c@acme.test").await,
            0,
            "the placeholder e-mail replaces the unverified address"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn expired_revoked_and_foreign_invitations_do_not_match() {
    bounded(async {
        let rig = rig("login_invited_not_pending").await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        rig.verify_domain("acme.test", rig.org()).await;
        let expired = rig
            .invite("old@acme.test", rig.org(), None, "org_admin", -60)
            .await;
        let revoked = rig
            .invite("gone@acme.test", rig.org(), None, "org_admin", 3600)
            .await;
        rig.revoke_invitation(revoked).await;
        let other_org = rig.fx.h.org("other").await;
        let foreign = rig
            .invite("far@acme.test", other_org, None, "org_admin", 3600)
            .await;

        for (subject, email) in [
            ("s1", "old@acme.test"),
            ("s2", "gone@acme.test"),
            ("s3", "far@acme.test"),
        ] {
            rig.ok(assertion(provider, subject, email, true, &[])).await;
            let user = rig.user_id(email).await;
            assert!(
                rig.memberships(user).await.is_empty(),
                "{email} joined through a dead or foreign invitation"
            );
        }
        assert!(!rig.accepted(expired).await);
        assert!(!rig.accepted(revoked).await);
        assert!(!rig.accepted(foreign).await);
        assert_eq!(rig.audits("identity.login_invited").await, 0);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_invitation_never_links_an_existing_account_and_stays_pending() {
    bounded(async {
        let rig = rig("login_invited_existing_account").await;
        let first = rig.platform_oidc().await;
        let org_provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        rig.verify_domain("acme.test", rig.org()).await;
        rig.ok(assertion(first, "s-owner", "dana@acme.test", true, &[]))
            .await;
        let dana = rig.user_id("dana@acme.test").await;
        let invitation = rig
            .invite("dana@acme.test", rig.org(), None, "org_admin", 3600)
            .await;
        let (users, identities) = (rig.users().await, rig.identities().await);

        let clash = rig
            .complete(assertion(
                org_provider,
                "s-impostor",
                "dana@acme.test",
                true,
                &[],
            ))
            .await;

        assert_eq!(clash, Err(LoginFailure::EmailInUse));
        assert_eq!(rig.users().await, users);
        assert_eq!(rig.identities().await, identities, "no link to dana");
        assert!(
            !rig.accepted(invitation).await,
            "the failed login rolled the consumption back"
        );
        assert!(rig.memberships(dana).await.is_empty());
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn placeholder_invalid_and_non_ascii_look_alike_addresses_never_match() {
    bounded(async {
        let rig = rig("login_invited_lookalike").await;
        rig.verify_domain("corp.invalid", rig.org()).await;
        rig.verify_domain("jit.invalid", rig.org()).await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        let corp = rig
            .invite("dev@corp.invalid", rig.org(), None, "org_admin", 3600)
            .await;
        let placeholder = rig
            .invite("someone@jit.invalid", rig.org(), None, "org_admin", 3600)
            .await;
        let kim = rig
            .invite("kim@acme.test", rig.org(), None, "org_admin", 3600)
            .await;
        rig.verify_domain("acme.test", rig.org()).await;

        let attempts = [
            ("s1", "dev@corp.invalid"),
            ("s2", "someone@jit.invalid"),
            ("s3", "\u{212A}im@acme.test"),
        ];
        for (subject, email) in attempts {
            let outcome = rig
                .complete(assertion(provider, subject, email, true, &[]))
                .await;
            if let Ok(session) = outcome {
                assert!(
                    rig.authenticate(&session)
                        .await
                        .unwrap()
                        .iter()
                        .all(|g| g.role != Role::OrgAdmin)
                );
            }
        }

        for id in [corp, placeholder, kim] {
            assert!(
                !rig.accepted(id).await,
                "an invitation was consumed by a look-alike"
            );
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn organization_policy_keeps_a_refused_invitation_pending() {
    bounded(async {
        let rig = rig("login_invited_policy").await;
        rig.verify_domain("acme.test", rig.org()).await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        let other = rig.platform_oidc().await;
        let invitation = rig
            .invite("pat@acme.test", rig.org(), None, "org_admin", 3600)
            .await;
        let policy = OrgAuthPolicy {
            sso_enforced: true,
            allowed_providers: vec![other],
        };
        rig.repo
            .put_auth_policy(&audit(), rig.org(), &policy)
            .await
            .unwrap();
        rig.directory.reload().await.unwrap();

        let refused = rig
            .complete(assertion(provider, "s-pat", "pat@acme.test", true, &[]))
            .await;

        assert_eq!(
            refused,
            Err(denied(LoginDenied::PolicyRequiresOtherProvider))
        );
        assert!(!rig.accepted(invitation).await);
        assert_eq!(rig.users_with_email("pat@acme.test").await, 0);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invited_login_at_the_user_limit_is_refused_and_leaves_the_invitation_pending() {
    bounded(async {
        let rig = rig("login_invited_limit").await;
        rig.verify_domain("acme.test", rig.org()).await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        let counted = rig.usage("users").await;
        rig.grant(&["org_idp"], json!({"max_users": counted})).await;
        let invitation = rig
            .invite("max@acme.test", rig.org(), None, "org_admin", 3600)
            .await;
        let users = rig.users().await;

        let over = rig
            .complete(assertion(provider, "s-max", "max@acme.test", true, &[]))
            .await;

        assert_eq!(over, Err(LoginFailure::LicenseLimit));
        assert_eq!(rig.users().await, users);
        assert!(!rig.accepted(invitation).await, "rolled back with the user");
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn one_invitation_is_consumed_once_by_concurrent_logins() {
    bounded(async {
        let rig = rig("login_invited_race").await;
        rig.verify_domain("acme.test", rig.org()).await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        let invitation = rig
            .invite("race@acme.test", rig.org(), None, "org_admin", 3600)
            .await;
        let counted = rig.usage("users").await;

        let results = join_all((0..4).map(|n| {
            rig.complete(assertion(
                provider,
                &format!("sub-{n}"),
                "race@acme.test",
                true,
                &[],
            ))
        }))
        .await;

        let succeeded = results.iter().filter(|r| r.is_ok()).count();
        assert_eq!(succeeded, 1, "{results:?}");
        assert!(
            results
                .iter()
                .filter_map(|r| r.as_ref().err())
                .all(|e| matches!(
                    e,
                    LoginFailure::EmailInUse | LoginFailure::Denied(_) | LoginFailure::Unavailable
                )),
            "{results:?}"
        );
        assert!(rig.accepted(invitation).await);
        assert_eq!(rig.users_with_email("race@acme.test").await, 1);
        assert_eq!(rig.identities().await, 1);
        assert_eq!(rig.usage("users").await, counted + 1);
        assert_eq!(rig.audits("identity.login_invited").await, 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_org_idp_cannot_consume_an_invitation_for_a_domain_its_org_has_not_verified() {
    bounded(async {
        let rig = rig("login_invited_unverified_domain").await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        sqlx::query!(
            "UPDATE identity_providers SET jit_enabled = false WHERE id = $1",
            to_uuid(provider.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        rig.directory.reload().await.unwrap();
        let invitation = rig
            .invite("victim@thirdparty.test", rig.org(), None, "org_admin", 3600)
            .await;

        let squat = rig
            .complete(assertion(
                provider,
                "s-squat",
                "victim@thirdparty.test",
                true,
                &[],
            ))
            .await;

        assert_eq!(squat, Err(denied(LoginDenied::NotProvisioned)));
        assert!(!rig.accepted(invitation).await);
        assert_eq!(rig.users_with_email("victim@thirdparty.test").await, 0);

        rig.pending_domain("pend.test", rig.org()).await;
        let pending_invitation = rig
            .invite("victim@pend.test", rig.org(), None, "org_admin", 3600)
            .await;
        let pending = rig
            .complete(assertion(provider, "s-pend", "victim@pend.test", true, &[]))
            .await;
        assert_eq!(
            pending,
            Err(denied(LoginDenied::NotProvisioned)),
            "a pending claim does not vouch"
        );
        assert!(!rig.accepted(pending_invitation).await);

        let other = rig.fx.h.org("other").await;
        rig.verify_domain("thirdparty.test", other).await;
        let foreign = rig
            .complete(assertion(
                provider,
                "s-squat",
                "victim@thirdparty.test",
                true,
                &[],
            ))
            .await;
        assert_eq!(foreign, Err(denied(LoginDenied::NotProvisioned)));
        assert!(!rig.accepted(invitation).await);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_invitation_authorizes_the_account_even_when_jit_is_off() {
    bounded(async {
        let rig = rig("login_invited_jit_off").await;
        rig.verify_domain("acme.test", rig.org()).await;
        let provider = rig.org_oidc(json!({}), Role::OrgAdmin).await;
        sqlx::query!(
            "UPDATE identity_providers SET jit_enabled = false WHERE id = $1",
            to_uuid(provider.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        rig.directory.reload().await.unwrap();
        let invitation = rig
            .invite("ivy@acme.test", rig.org(), None, "org_admin", 3600)
            .await;

        let uninvited = rig
            .complete(assertion(
                provider,
                "s-uninvited",
                "uninvited@acme.test",
                true,
                &[],
            ))
            .await;
        assert_eq!(uninvited, Err(denied(LoginDenied::NotProvisioned)));
        assert_eq!(rig.users_with_email("uninvited@acme.test").await, 0);

        let invited = rig
            .ok(assertion(provider, "s-ivy", "ivy@acme.test", true, &[]))
            .await;

        assert!(rig.authenticate(&invited).await.is_ok());
        assert!(rig.accepted(invitation).await);
        assert_eq!(rig.users_with_email("ivy@acme.test").await, 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn logout_sends_the_browser_to_the_end_session_endpoint_of_the_session_provider() {
    bounded(async {
        let rig = Rig::new("login_logout_end_session", NoSsoWebhook).await;
        let with_end = rig
            .provider(
                None,
                ProviderKind::Oidc,
                oidc_config(json!({"end_session_endpoint": "https://idp.example.test/logout"})),
                Role::OrgAdmin,
            )
            .await;
        let without_end = rig.platform_oidc().await;
        let user = rig.fx.h.user("logout@example.test", None).await;

        let via_provider = rig
            .sessions
            .issue(user, Some(with_end), &ctx())
            .await
            .unwrap();
        assert_eq!(
            rig.sessions.logout(&via_provider.session_id).await,
            Ok(Some(
                url::Url::parse("https://idp.example.test/logout").unwrap()
            ))
        );

        let plain_provider = rig
            .sessions
            .issue(user, Some(without_end), &ctx())
            .await
            .unwrap();
        assert_eq!(
            rig.sessions.logout(&plain_provider.session_id).await,
            Ok(None)
        );

        let local = rig.sessions.issue(user, None, &ctx()).await.unwrap();
        assert_eq!(rig.sessions.logout(&local.session_id).await, Ok(None));

        assert_eq!(
            rig.sessions
                .logout(&SecretValue::new("not-a-session-id"))
                .await,
            Ok(None)
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn repository_failures_during_a_login_are_unavailable_and_create_nobody() {
    bounded(async {
        let rig = rig("login_repo_faults").await;
        let provider = rig.platform_oidc().await;
        let switches = Arc::new(LoginSwitches::default());
        let sessions = Arc::new(Sessions::new(
            Arc::new(FlakyLogin::new(
                PgLoginRepo::new(&rig.fx.h.pools),
                Arc::clone(&switches),
            )),
            RedisSessionStore::new(
                connect(&rig._redis).await,
                KeySpace::new(rig._redis.prefix()),
            ),
            rig.directory.clone(),
            rig.fx.clock.clone(),
        ));
        let login = LoginOrchestrator::new(
            Arc::clone(&sessions),
            rig.license.clone(),
            UlidGen,
            NoSsoWebhook,
        );
        let fay = || assertion(provider, "sub-fay", "fay@example.test", true, &[]);
        let users = rig.users().await;
        let identities = rig.identities().await;

        for down in [
            &switches.login_facts,
            &switches.apply_login,
            &switches.apply_raced,
        ] {
            LoginSwitches::set(down, true);
            assert_eq!(
                login.complete(fay(), &ctx()).await.map(|_| ()),
                Err(LoginFailure::Unavailable)
            );
            LoginSwitches::set(down, false);
            assert_eq!(rig.users().await, users, "a failed login creates nobody");
            assert_eq!(rig.identities().await, identities);
        }

        login.complete(fay(), &ctx()).await.unwrap();
        assert_eq!(rig.users().await, users + 1);
        LoginSwitches::set(&switches.session_subject, true);
        assert_eq!(
            login.complete(fay(), &ctx()).await.map(|_| ()),
            Err(LoginFailure::Unavailable),
            "a known user whose session cannot be issued is not told they are unknown"
        );
        LoginSwitches::set(&switches.session_subject, false);
        assert!(login.complete(fay(), &ctx()).await.is_ok());
    })
    .await;
}
