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
use ulid::Ulid;

use crate::app::keys::{Fx, TestClock, fixture};
use crate::infra_identity::webhook::{Redirected, SECRET, StaticSecrets, loopback_policy};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

const DAY: SignedDuration = SignedDuration::from_hours(24);

type Sess = Sessions<PgLoginRepo, RedisSessionStore, TestClock, PgIdentityRepo>;
type Orchestrator<W> =
    LoginOrchestrator<PgLoginRepo, RedisSessionStore, TestClock, PgIdentityRepo, UlidGen, W>;
type Outcome = Result<IssuedSession, LoginFailure>;

fn ctx() -> RequestContext {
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

fn audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

fn assertion(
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

fn oidc_config(extra: Value) -> Value {
    let mut config = json!({
        "template": "generic", "issuer": "https://idp.example.test", "client_id": "cid",
        "scopes": ["openid", "email"], "email_trust": "verified_claim",
    });
    if let (Some(base), Some(more)) = (config.as_object_mut(), extra.as_object()) {
        base.extend(more.clone());
    }
    config
}

fn denied(reason: LoginDenied) -> LoginFailure {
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

struct Rig<W> {
    fx: Fx,
    _redis: TestRedis,
    repo: PgIdentityRepo,
    directory: IdentityDirectory<PgIdentityRepo>,
    sessions: Arc<Sess>,
    login: Orchestrator<W>,
    keys: TestKeys,
    service: LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>,
    evaluator: LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>,
}

impl<W: SsoWebhookClient> Rig<W> {
    async fn new(case: &str, webhook: W) -> Rig<W> {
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
        let login = LoginOrchestrator::new(Arc::clone(&sessions), handle, UlidGen, webhook);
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
        }
    }

    fn org(&self) -> OrgId {
        self.fx.org
    }

    fn team(&self) -> TeamId {
        self.fx.team
    }

    async fn provider(
        &self,
        owner: Option<OrgId>,
        kind: ProviderKind,
        config: Value,
        max_role: Role,
    ) -> IdentityProviderId {
        let id = IdentityProviderId::new(Ulid::new());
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

    async fn platform_oidc(&self) -> IdentityProviderId {
        self.provider(
            None,
            ProviderKind::Oidc,
            oidc_config(json!({})),
            Role::OrgAdmin,
        )
        .await
    }

    async fn org_oidc(&self, extra: Value, max_role: Role) -> IdentityProviderId {
        self.provider(
            Some(self.org()),
            ProviderKind::Oidc,
            oidc_config(extra),
            max_role,
        )
        .await
    }

    async fn map(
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

    async fn verify_domain(&self, domain: &str, org: OrgId) {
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

    async fn pending_domain(&self, domain: &str, org: OrgId) {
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

    async fn invite(&self, user: UserId, expires_in: &str) {
        let token = Ulid::new().to_string();
        sqlx::query!(
            "INSERT INTO invitations (id, org_id, team_id, user_id, role, token_sha256, expires_at, created_by)
             VALUES ($1, $2, $3, $4, 'member', sha256($5), now() + $6::text::interval, 'test')",
            to_uuid(Ulid::new()),
            to_uuid(self.org().ulid()),
            to_uuid(self.team().ulid()),
            to_uuid(user.ulid()),
            token.as_bytes(),
            expires_in
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    async fn complete(&self, a: VerifiedAssertion) -> Outcome {
        self.login.complete(a, &ctx()).await
    }

    async fn ok(&self, a: VerifiedAssertion) -> IssuedSession {
        self.complete(a).await.unwrap()
    }

    async fn authenticate(&self, s: &IssuedSession) -> Result<Vec<RoleGrant>, AuthError> {
        self.sessions
            .authenticate(&s.session_id, None, None, false, &ctx())
            .await
            .map(|actor| actor.subject.grants)
    }

    async fn user_id(&self, email: &str) -> UserId {
        let id = sqlx::query_scalar!(
            "SELECT id FROM users WHERE lower(email) = $1 AND deleted_at IS NULL",
            email
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        UserId::new(Ulid::from(id))
    }

    async fn users(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM users WHERE deleted_at IS NULL"#)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    async fn identities(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM user_identities"#)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    async fn usage(&self, name: &str) -> i64 {
        sqlx::query_scalar!("SELECT value FROM license_usage WHERE name = $1", name)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    async fn license_events(&self) -> i64 {
        sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM event_outbox WHERE kind = 'license'"#)
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    async fn audits(&self, action: &str) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = $1"#,
            action
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn memberships(&self, user: UserId) -> Vec<(String, Option<Ulid>, bool)> {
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

    async fn platform_role(&self, user: UserId) -> Option<String> {
        sqlx::query_scalar!(
            "SELECT platform_role FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn pg_now(&self) -> Timestamp {
        let us = sqlx::query_scalar!(
            r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "us!""#
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        ts_from_micros(us).unwrap()
    }

    async fn grant(&self, features: &[&str], limits: Value) {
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
            "limits": limits,
        }))
        .unwrap();
        let envelope = sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap();
        self.service
            .import(&self.fx.h.root, &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        self.evaluator.evaluate_once().await.unwrap();
    }
}

async fn rig(case: &str) -> Rig<NoSsoWebhook> {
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
async fn invited_user_is_linked_on_first_login() {
    bounded(async {
        let rig = rig("login_invited").await;
        let provider = rig.platform_oidc().await;
        let invited = rig.fx.h.user("bob@example.test", None).await;
        rig.invite(invited, "1 day").await;
        let users = rig.users().await;

        let session = rig
            .ok(assertion(provider, "bob-sub", "Bob@Example.test", true, &[]))
            .await;

        assert_eq!(rig.users().await, users, "the pre-created user is linked, not duplicated");
        let linked = sqlx::query_scalar!(
            "SELECT user_id FROM user_identities WHERE provider_id = $1 AND subject = 'bob-sub'",
            to_uuid(provider.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(linked, to_uuid(invited.ulid()));
        let accepted = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM invitations WHERE user_id = $1 AND accepted_at IS NOT NULL"#,
            to_uuid(invited.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(accepted, 1);
        assert_eq!(
            rig.memberships(invited).await,
            vec![("member".to_owned(), Some(rig.team().ulid()), false)],
            "the invitation's own membership, not one owned by the provider"
        );
        assert!(rig.authenticate(&session).await.is_ok());
        assert_eq!(rig.audits("identity.link").await, 1);

        let reuse = rig
            .complete(assertion(provider, "mallory-sub", "bob@example.test", true, &[]))
            .await;
        assert_eq!(reuse, Err(LoginFailure::EmailInUse), "a used invitation links nobody else");
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invitation_needs_trusted_email_and_must_be_live() {
    bounded(async {
        let rig = rig("login_invitation_gates").await;
        let provider = rig.platform_oidc().await;
        let untrusted = rig.fx.h.user("carol@example.test", None).await;
        let expired = rig.fx.h.user("dave@example.test", None).await;
        rig.invite(untrusted, "1 day").await;
        rig.invite(expired, "-1 hour").await;
        let identities = rig.identities().await;

        let unverified = rig
            .complete(assertion(provider, "c", "carol@example.test", false, &[]))
            .await;
        let late = rig
            .complete(assertion(provider, "d", "dave@example.test", true, &[]))
            .await;

        assert!(
            unverified.is_ok(),
            "an untrusted e-mail gets a placeholder user"
        );
        assert_eq!(late, Err(LoginFailure::EmailInUse));
        assert_eq!(rig.identities().await, identities + 1);
        let carol_links = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM user_identities WHERE user_id = $1"#,
            to_uuid(untrusted.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(carol_links, 0, "the invited user is not linked");
        let accepted = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM invitations WHERE accepted_at IS NOT NULL"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(accepted, 0);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn one_invitation_is_used_once_under_concurrency() {
    bounded(async {
        let rig = rig("login_invitation_race").await;
        let provider = rig.platform_oidc().await;
        let invited = rig.fx.h.user("erin@example.test", None).await;
        rig.invite(invited, "1 day").await;
        let users = rig.users().await;

        let results = join_all((0..4).map(|n| {
            rig.complete(assertion(
                provider,
                &format!("racer-{n}"),
                "erin@example.test",
                true,
                &[],
            ))
        }))
        .await;

        let wins = results.iter().filter(|r| r.is_ok()).count();
        assert_eq!(wins, 1, "{results:?}");
        assert!(
            results
                .iter()
                .filter_map(|r| r.as_ref().err())
                .all(|e| *e == LoginFailure::EmailInUse),
            "{results:?}"
        );
        assert_eq!(rig.users().await, users);
        let links = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM user_identities WHERE user_id = $1"#,
            to_uuid(invited.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(links, 1);
        assert_eq!(rig.memberships(invited).await.len(), 1);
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
        rig.invite(manual, "1 day").await;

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
        rig.invite(bob, "1 day").await;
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
            .ok(assertion(
                provider,
                "bob-sub",
                "bob@example.test",
                true,
                &[],
            ))
            .await;
        let dana = rig
            .ok(assertion(
                provider,
                "dana-sub",
                "dana@example.test",
                true,
                &[],
            ))
            .await;

        assert!(rig.authenticate(&owner).await.is_ok());
        assert!(rig.authenticate(&dana).await.is_ok());
        let linked =
            sqlx::query_scalar!("SELECT user_id FROM user_identities WHERE subject = 'bob-sub'")
                .fetch_one(&rig.fx.h.pool)
                .await
                .unwrap();
        assert_eq!(
            linked,
            to_uuid(bob.ulid()),
            "the owner is linked through the invitation"
        );
        assert_eq!(rig.memberships(bob).await.len(), 1);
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
