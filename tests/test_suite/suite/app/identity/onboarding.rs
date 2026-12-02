//! Invitations and onboarding (plan Task 27; design §8.23.23, D21; R-4) over PostgreSQL and
//! Redis: link and onboarding tokens, the claim, role and scope limits, single sign-on
//! organizations and the account-takeover defences of the claim.

use std::net::IpAddr;
use std::sync::Arc;

use axum::Router;
use axum::http::StatusCode;
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use futures_util::future::join_all;
use ipnet::IpNet;
use jiff::SignedDuration;
use litellm_app::UlidGen;
use litellm_app::admin::throttle::{AdminRateGate, AdminThrottle, AdminThrottleConfig};
use litellm_app::auth::{AuthError, RequestContext};
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::local::{LocalLogin, LoginError, LoginResult};
use litellm_app::identity::onboarding::{
    INVITATION_TTL, InvitationCreated, InviteRequest, ONBOARDING_TOKEN_TTL, Onboarding,
    OnboardingError,
};
use litellm_app::identity::sessions::{IssuedSession, Sessions};
use litellm_app::license::{GateCounters, LicenseEvaluator, LicenseHandle, LicenseService};
use litellm_domain::authz::Role;
use litellm_domain::identity::login::{InviteEmailRejection, OrgAuthPolicy};
use litellm_domain::identity::mapping::RoleSync;
use litellm_domain::identity::password::{PasswordPolicy, PasswordRejection};
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{
    EventId, IdentityProviderId, InvitationId, LicenseId, MembershipId, OrgId, TeamId, UserId,
};
use litellm_domain::keys::hash_token;
use litellm_domain::license::limits::{LimitPoint, Limits};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_identity::{Argon2Hasher, HibpClient};
use litellm_infra_license::Ed25519Verifier;
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::{to_uuid, ts_from_micros};
use litellm_infra_postgres::invitations::PgInvitationRepo;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_redis::{
    KeySpace, RedisClient, RedisFlowStore, RedisLimiter, RedisLoginThrottle, RedisSessionStore,
};
use litellm_infra_secrets::{KeyRing, KeyRingSubkeys};
use litellm_license_signer::sign_license;
use litellm_ports::clock::Clock;
use litellm_ports::identity::{
    ClaimError, DeliveryError, IdentityRepo, InvitationClaim, InvitationDelivery, InvitationRepo,
    LoginRepo, NewInvitation, NewProvider, ProviderDraft, ProviderMode,
};
use litellm_ports::license::LimitContext;
use litellm_ports::secrets::{KekId, KekState, RewrapPhase, SubkeyPurpose};
use litellm_ports::sessions::SessionHash;
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use litellm_test_suite::license_keys::TestKeys;
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::spans::set_thread_default;
use litellm_util::secret::SecretValue;
use rand::RngCore;
use rand::rngs::OsRng;
use serde_json::json;
use ulid::Ulid;
use url::Url;

use crate::app::keys::{Fx, TestClock, fixture};
use crate::infra_redis::limiter::connect;
use crate::support::{LogBuf, bounded};

const PASSWORD: &str = "correct horse battery staple";
pub(in crate::app) const BASE: &str = "https://gw.example.test";
const BREACHED: &str = "password";
const BREACHED_SUFFIX: &str = "1E4C9B93F3F0682250B6CF8331B7EE68FD8";

type Sess = Sessions<PgLoginRepo, RedisSessionStore, TestClock, PgIdentityRepo>;
type Login = LocalLogin<
    PgLoginRepo,
    Argon2Hasher,
    HibpClient,
    RedisLoginThrottle,
    RedisFlowStore,
    RedisSessionStore,
    TestClock,
    PgIdentityRepo,
    UlidGen,
>;
type Onb = Onboarding<
    PgInvitationRepo,
    PgTenancyRepo,
    PgLoginRepo,
    Argon2Hasher,
    HibpClient,
    RedisSessionStore,
    TestClock,
    PgIdentityRepo,
    UlidGen,
    KeyRingSubkeys,
    RecordingDelivery,
>;

fn here() -> RequestContext {
    RequestContext {
        peer: IpAddr::from([10, 0, 0, 2]),
        client_ip: IpAddr::from([203, 0, 113, 9]),
        route: "/auth/v1/invitations/claim".to_owned(),
        trusted_peer: false,
        identity_headers: std::collections::BTreeMap::new(),
        method: "POST".to_owned(),
        webhook_headers: std::collections::BTreeMap::new(),
    }
}

fn secret(text: &str) -> SecretValue {
    SecretValue::new(text)
}

fn audit() -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::System,
        actor_id: "test".to_owned(),
    }
}

fn kek_material() -> SecretValue {
    let mut bytes = [0_u8; 32];
    OsRng.fill_bytes(&mut bytes);
    SecretValue::new(STANDARD.encode(bytes))
}

fn ring(ids: &[&str]) -> Arc<KeyRing> {
    let ring = ids
        .iter()
        .map(|id| KeyRing::from_material(KekId((*id).to_owned()), kek_material()).unwrap())
        .reduce(|a, b| a.merge(b).unwrap())
        .unwrap();
    Arc::new(ring)
}

pub(in crate::app) fn kek_state(
    active: &str,
    target: Option<&str>,
    phase: RewrapPhase,
) -> KekState {
    KekState {
        active: KekId(active.to_owned()),
        target: target.map(|t| KekId(t.to_owned())),
        phase,
    }
}

pub(in crate::app) fn subkeys(ring: &Arc<KeyRing>, state: &KekState) -> KeyRingSubkeys {
    KeyRingSubkeys::new(Arc::clone(ring), state)
}

#[derive(Clone, Default)]
pub(in crate::app) struct RecordingDelivery {
    sent: Arc<std::sync::Mutex<Vec<(String, SecretValue)>>>,
    fail: Arc<std::sync::atomic::AtomicBool>,
}

impl RecordingDelivery {
    fn sent(&self) -> Vec<(String, SecretValue)> {
        self.sent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn link_to(&self, email: &str) -> SecretValue {
        let wanted = email.to_lowercase();
        self.sent()
            .into_iter()
            .rev()
            .find(|(to, _)| *to == wanted)
            .map(|(_, link)| link)
            .unwrap()
    }

    fn failing(&self, fail: bool) {
        self.fail.store(fail, std::sync::atomic::Ordering::SeqCst);
    }
}

impl InvitationDelivery for RecordingDelivery {
    async fn deliver(&self, email: &str, link: SecretValue) -> Result<(), DeliveryError> {
        if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(DeliveryError::Failed("mail relay down".to_owned()));
        }
        self.sent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((email.to_owned(), link));
        Ok(())
    }
}

fn query_of(url: &SecretValue, key: &str) -> SecretValue {
    let parsed = Url::parse(url.expose()).unwrap();
    let value = parsed
        .query_pairs()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.into_owned())
        .unwrap();
    SecretValue::new(value)
}

fn session_hash(issued: &IssuedSession) -> SessionHash {
    SessionHash(hash_token(issued.session_id.expose()).0)
}

struct HibpStub {
    addr: std::net::SocketAddr,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for HibpStub {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn hibp_stub() -> HibpStub {
    let body = format!("0018A45C4D1DEF81644B54AB7F969B88D65:2\r\n{BREACHED_SUFFIX}:3861493");
    let app = Router::new().fallback(move || {
        let body = body.clone();
        async move { (StatusCode::OK, body) }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    HibpStub { addr, task }
}

/// The per-actor invitation counter over the test Redis, `per_min` invitations a minute.
fn invitation_throttle(
    client: &RedisClient,
    redis: &TestRedis,
    per_min: u64,
) -> Arc<dyn AdminRateGate> {
    Arc::new(AdminThrottle::new(
        Arc::new(RedisLimiter::new(
            client.clone(),
            KeySpace::new(redis.prefix()),
            std::time::Duration::from_secs(30),
        )),
        AdminThrottleConfig {
            read_per_min: 1_000,
            write_per_min: 1_000,
            expensive_per_min: 1_000,
            invitation_per_min: per_min,
        },
    ))
}

fn stub_client(http: &HttpClients, stub: &HibpStub) -> HibpClient {
    let loopback: IpNet = "127.0.0.0/8".parse().unwrap();
    HibpClient::with_endpoint(
        http,
        format!("http://{}/range/", stub.addr),
        UrlPolicy::with_allowed(vec![loopback]),
    )
}

fn build_onboarding(
    fx: &Fx,
    sessions: &Arc<Sess>,
    subkeys: KeyRingSubkeys,
    breached: HibpClient,
    delivery: RecordingDelivery,
    license: LicenseHandle,
    invite_throttle: Arc<dyn AdminRateGate>,
) -> Onb {
    Onboarding {
        invitations: PgInvitationRepo::new(&fx.h.pools),
        delivery,
        tenancy: PgTenancyRepo::new(&fx.h.pools),
        hasher: Argon2Hasher::new(),
        breached,
        sessions: Arc::clone(sessions),
        subkeys,
        clock: fx.clock.clone(),
        ids: UlidGen,
        license,
        invite_throttle,
        public_base_url: Url::parse(BASE).unwrap(),
    }
}

pub(in crate::app) struct Rig {
    pub(in crate::app) fx: Fx,
    _redis: TestRedis,
    identity: PgIdentityRepo,
    logins: PgLoginRepo,
    directory: IdentityDirectory<PgIdentityRepo>,
    pub(in crate::app) http: HttpClients,
    pub(in crate::app) sessions: Arc<Sess>,
    login: Login,
    pub(in crate::app) keys: Arc<KeyRing>,
    onboarding: Onb,
    pub(in crate::app) license: LicenseHandle,
    delivery: RecordingDelivery,
    pub(in crate::app) invite_throttle: Arc<dyn AdminRateGate>,
    service: LicenseService<PgLicenseRepo, Ed25519Verifier, UlidGen>,
    evaluator: LicenseEvaluator<PgLicenseRepo, Ed25519Verifier>,
    keys_license: TestKeys,
}

impl Rig {
    pub(in crate::app) async fn new(case: &str) -> Rig {
        Rig::with_invitation_limit(case, 1_000).await
    }

    /// A rig whose actors may create `per_min` invitations a minute.
    async fn with_invitation_limit(case: &str, per_min: u64) -> Rig {
        let fx = fixture(case).await;
        let redis = TestRedis::new(case).unwrap();
        let identity = PgIdentityRepo::new(&fx.h.pools);
        let logins = PgLoginRepo::new(&fx.h.pools);
        let directory = IdentityDirectory::load(identity.clone()).await.unwrap();
        let http = HttpClients::new(HttpConfig::default()).unwrap();
        let client = connect(&redis).await;
        let key_space = || KeySpace::new(redis.prefix());
        let invite_throttle = invitation_throttle(&client, &redis, per_min);
        let sessions = Arc::new(Sessions::new(
            Arc::new(logins.clone()),
            RedisSessionStore::new(client.clone(), key_space()),
            directory.clone(),
            fx.clock.clone(),
        ));
        let login = LocalLogin::new(
            Argon2Hasher::new(),
            HibpClient::new(&http),
            RedisLoginThrottle::new(client.clone(), key_space()),
            RedisFlowStore::new(client, key_space()),
            Arc::clone(&sessions),
            UlidGen,
        );
        let keys = ring(&["kek-a", "kek-b"]);
        let delivery = RecordingDelivery::default();
        let keys_license = TestKeys::load().unwrap();
        let license_repo = PgLicenseRepo::new(&fx.h.pools, Arc::new(UlidGen));
        let (handle, writer) = LicenseHandle::new();
        let verifier = || Ed25519Verifier::new(keys_license.trusted().unwrap());
        let evaluator = LicenseEvaluator::new(license_repo.clone(), verifier(), writer);
        let service = LicenseService::new(
            license_repo.clone(),
            verifier(),
            handle.clone(),
            Arc::new(GateCounters::default()),
            UlidGen,
        );
        let onboarding = build_onboarding(
            &fx,
            &sessions,
            subkeys(&keys, &kek_state("kek-a", None, RewrapPhase::Idle)),
            HibpClient::new(&http),
            delivery.clone(),
            handle.clone(),
            Arc::clone(&invite_throttle),
        );
        Rig {
            service,
            evaluator,
            keys_license,
            delivery,
            fx,
            _redis: redis,
            identity,
            logins,
            directory,
            http,
            sessions,
            login,
            keys,
            onboarding,
            license: handle,
            invite_throttle,
        }
    }

    fn onboard(&self, subkeys: KeyRingSubkeys, breached: HibpClient) -> Onb {
        build_onboarding(
            &self.fx,
            &self.sessions,
            subkeys,
            breached,
            self.delivery.clone(),
            self.onboarding.license.clone(),
            Arc::clone(&self.invite_throttle),
        )
    }

    pub(in crate::app) fn org(&self) -> OrgId {
        self.fx.org
    }

    pub(in crate::app) fn team(&self) -> TeamId {
        self.fx.team
    }

    pub(in crate::app) fn root(&self) -> &Actor {
        &self.fx.h.root
    }

    async fn org_admin(&self, email: &str, org: OrgId) -> Actor {
        let user = self.fx.h.user(email, None).await;
        self.fx.h.member(user, org, None, Role::OrgAdmin).await
    }

    async fn invite(
        &self,
        actor: &Actor,
        team: Option<TeamId>,
        email: &str,
        role: Role,
    ) -> Result<InvitationCreated, OnboardingError> {
        self.onboarding
            .invite(
                actor,
                InviteRequest {
                    org: self.org(),
                    team,
                    email: email.to_owned(),
                    role,
                },
            )
            .await
    }

    /// An invitation of `email` as a `member` of the fixture team, issued by the root actor.
    async fn member_invite(&self, email: &str) -> (InvitationCreated, SecretValue) {
        let link = self
            .invite(self.root(), Some(self.team()), email, Role::Member)
            .await
            .unwrap();
        let token = query_of(&self.delivery.link_to(email), "invite");
        (link, token)
    }

    async fn onboarding_token(&self, link_token: &SecretValue) -> SecretValue {
        self.onboarding.get_token(link_token).await.unwrap().token
    }

    async fn claim(&self, token: &SecretValue) -> Result<IssuedSession, OnboardingError> {
        self.onboarding
            .claim(token.clone(), secret(PASSWORD), &here())
            .await
    }

    async fn user_of(&self, email: &str) -> Option<UserId> {
        sqlx::query_scalar!(
            "SELECT id FROM users WHERE email = $1 AND deleted_at IS NULL",
            email
        )
        .fetch_optional(&self.fx.h.pool)
        .await
        .unwrap()
        .map(|id| UserId::new(Ulid::from(id)))
    }

    /// A link of `user` to `provider`.
    async fn link(&self, user: UserId, provider: IdentityProviderId) {
        sqlx::query!(
            "INSERT INTO user_identities (id, user_id, provider_id, subject, channel, linked_by)
             VALUES ($1, $2, $3, 'sub-1', 'org_idp', 'test')",
            to_uuid(Ulid::new()),
            to_uuid(user.ulid()),
            to_uuid(provider.ulid())
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
    }

    async fn settings(&self, change: impl FnOnce(&mut litellm_domain::identity::AuthSettings)) {
        let (mut settings, version) = self.identity.get_auth_settings().await.unwrap();
        change(&mut settings);
        self.identity
            .update_auth_settings(&audit(), version, &settings, false)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
    }

    async fn policy(&self, sso_enforced: bool) {
        let policy = OrgAuthPolicy {
            sso_enforced,
            allowed_providers: vec![],
        };
        self.identity
            .put_auth_policy(&audit(), self.org(), &policy)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
    }

    async fn provider(&self, mode: ProviderMode) -> IdentityProviderId {
        self.provider_of(Some(self.org()), mode).await
    }

    async fn provider_of(&self, owner: Option<OrgId>, mode: ProviderMode) -> IdentityProviderId {
        let id = IdentityProviderId::new(Ulid::new());
        let draft = ProviderDraft {
            owner_org: owner,
            name: format!("provider-{id}"),
            kind: ProviderKind::Oidc,
            enabled: true,
            mode,
            config: json!({
                "template": "generic", "issuer": "https://idp.example.test", "client_id": "cid",
                "scopes": ["openid", "email"], "email_trust": "verified_claim",
            }),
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
        id
    }

    /// Installs a license with `limits` and publishes its evaluation to the onboarding service.
    async fn grant_limits(&self, limits: serde_json::Value) {
        let now = ts_from_micros(
            sqlx::query_scalar!(
                r#"SELECT (extract(epoch from transaction_timestamp()) * 1000000)::bigint AS "us!""#
            )
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap(),
        )
        .unwrap();
        let day = SignedDuration::from_hours(24);
        let key = self.keys_license.key("lic-test-a").unwrap();
        let payload = serde_json::to_vec(&json!({
            "license_id": LicenseId::new(Ulid::new()).to_string(),
            "licensee": {"name": "Example Licensee", "contact": "ops@example.invalid"},
            "issued_at": (now - day).to_string(),
            "not_before": (now - day * 200).to_string(),
            "expires_at": (now + day * 100).to_string(),
            "grace_days": 14,
            "features": [],
            "limits": limits,
        }))
        .unwrap();
        let envelope = sign_license(&payload, &key.signer(), &key.trusted_key()).unwrap();
        self.service
            .import(self.root(), &[envelope], &Ulid::new().to_string())
            .await
            .unwrap();
        self.evaluator.evaluate_once().await.unwrap();
    }

    fn advance(&self, by: SignedDuration) {
        self.fx.clock.advance(by);
    }

    async fn password_hash(&self, user: UserId) -> Option<String> {
        sqlx::query_scalar!(
            "SELECT password_hash FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn accepted(&self, invitation: InvitationId) -> bool {
        sqlx::query_scalar!(
            r#"SELECT accepted_at IS NOT NULL AS "accepted!" FROM invitations WHERE id = $1"#,
            to_uuid(invitation.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn memberships(&self, user: UserId) -> Vec<(String, Option<Ulid>)> {
        sqlx::query!(
            "SELECT role, team_id FROM memberships WHERE user_id = $1 ORDER BY role",
            to_uuid(user.ulid())
        )
        .fetch_all(&self.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| (r.role, r.team_id.map(Ulid::from)))
        .collect()
    }

    async fn count(&self, table: &str) -> i64 {
        let n = match table {
            "users" => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM users"#)
                    .fetch_one(&self.fx.h.pool)
                    .await
            }
            "invitations" => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM invitations"#)
                    .fetch_one(&self.fx.h.pool)
                    .await
            }
            "identities" => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM user_identities"#)
                    .fetch_one(&self.fx.h.pool)
                    .await
            }
            "domains" => {
                sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM org_email_domains"#)
                    .fetch_one(&self.fx.h.pool)
                    .await
            }
            other => panic!("unknown table {other}"),
        };
        n.unwrap()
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

    async fn user_seats(&self) -> i64 {
        sqlx::query_scalar!("SELECT value FROM license_usage WHERE name = 'users'")
            .fetch_one(&self.fx.h.pool)
            .await
            .unwrap()
    }

    /// Every text the database keeps about audits and outbox events.
    async fn recorded_text(&self) -> String {
        let audit = sqlx::query_scalar!(
            r#"SELECT coalesce(string_agg(details::text || actor_id || target_id, ' '), '') AS "t!"
                 FROM audit_log"#
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        let outbox = sqlx::query_scalar!(
            r#"SELECT coalesce(string_agg(metadata::text, ' '), '') AS "t!" FROM event_outbox"#
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap();
        format!("{audit} {outbox}")
    }

    fn repo(&self) -> PgInvitationRepo {
        PgInvitationRepo::new(&self.fx.h.pools)
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invite_get_token_claim_end_to_end() {
    bounded(async {
        let rig = Rig::new("onb_e2e").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let (users, seats) = (rig.count("users").await, rig.user_seats().await);
        let link = rig
            .invite(&oa, Some(rig.team()), "Alice@Example.test", Role::Member)
            .await
            .unwrap();
        let delivered = rig.delivery.link_to("alice@example.test");
        let invite = query_of(&delivered, "invite");
        let url = Url::parse(delivered.expose()).unwrap();
        assert_eq!(
            (url.host_str(), url.path()),
            (Some("gw.example.test"), "/ui/onboarding")
        );
        assert_eq!(
            (rig.count("users").await, rig.user_seats().await),
            (users, seats),
            "an invitation creates no account and takes no seat"
        );
        let stored = sqlx::query!(
            "SELECT token_sha256, email FROM invitations WHERE id = $1",
            to_uuid(link.invitation.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            stored.token_sha256,
            hash_token(invite.expose()).0.to_vec(),
            "only the hash is stored"
        );
        assert_eq!(stored.email, "alice@example.test");
        assert!(
            !format!("{link:?}").contains(invite.expose()),
            "Debug hides the link token"
        );

        let token = rig.onboarding.get_token(&invite).await.unwrap();
        let ttl_end = rig
            .fx
            .clock
            .now()
            .checked_add(ONBOARDING_TOKEN_TTL)
            .unwrap();
        assert_eq!(token.expires_at, ttl_end);
        assert_eq!(query_of(&token.login_url, "token"), token.token);
        assert!(!format!("{token:?}").contains(token.token.expose()));

        let session = rig.claim(&token.token).await.unwrap();
        let user = rig.user_of("alice@example.test").await.unwrap();
        assert!(rig.accepted(link.invitation).await);
        assert_eq!(
            rig.memberships(user).await,
            vec![("member".to_owned(), Some(rig.team().ulid()))]
        );
        assert_eq!(
            rig.user_seats().await,
            seats + 1,
            "the seat is taken by the claim"
        );
        let phc = rig.password_hash(user).await.unwrap();
        assert!(phc.starts_with("$argon2id$") && !phc.contains(PASSWORD));
        assert!(
            rig.sessions
                .authenticate(&session.session_id, None, None, false, &here())
                .await
                .is_ok()
        );
        assert_eq!(
            rig.sessions
                .authenticate(&session.session_id, None, None, true, &here())
                .await,
            Err(AuthError::CsrfFailed),
            "the new session enforces CSRF"
        );
        assert!(
            rig.sessions
                .authenticate(
                    &session.session_id,
                    Some(&session.csrf),
                    Some(&session.csrf),
                    true,
                    &here()
                )
                .await
                .is_ok()
        );
        let live = rig.sessions.list(rig.root(), user).await.unwrap();
        assert!(live.len() == 1 && live[0].hash == session_hash(&session));
        let login = rig
            .login
            .login("alice@example.test", secret(PASSWORD), &here(), false)
            .await;
        assert!(
            matches!(login, Ok(LoginResult::Session(_))),
            "the new password logs in"
        );
        let wrong = rig
            .login
            .login(
                "alice@example.test",
                secret("wrong-password-0123456789"),
                &here(),
                false,
            )
            .await;
        assert_eq!(wrong.unwrap_err(), LoginError::InvalidCredentials);
        assert_eq!(rig.audits("invitation.create").await, 1);
        assert_eq!(rig.audits("invitation.claim").await, 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_is_single_use_under_concurrency() {
    bounded(async {
        let rig = Rig::new("onb_concurrent").await;
        let (link, invite) = rig.member_invite("race@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        let users = rig.count("users").await;
        let attempts = (0..8).map(|i| {
            let (onboarding, token) = (&rig.onboarding, token.clone());
            async move {
                onboarding
                    .claim(token, secret(&format!("{PASSWORD}-{i}")), &here())
                    .await
            }
        });
        let results = join_all(attempts).await;
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
        for failed in results.iter().filter(|r| r.is_err()) {
            assert_eq!(
                failed.as_ref().unwrap_err(),
                &OnboardingError::AlreadyAccepted
            );
        }
        let user = rig.user_of("race@example.test").await.unwrap();
        assert_eq!(rig.memberships(user).await.len(), 1);
        assert_eq!(rig.count("users").await, users + 1);
        assert!(rig.accepted(link.invitation).await);
        assert_eq!(rig.audits("invitation.claim").await, 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn token_expires_after_fifteen_minutes() {
    bounded(async {
        let rig = Rig::new("onb_expiry").await;
        let (_, first_invite) = rig.member_invite("first@example.test").await;
        let (second, second_invite) = rig.member_invite("second@example.test").await;
        let first_token = rig.onboarding_token(&first_invite).await;
        let second_token = rig.onboarding_token(&second_invite).await;

        rig.advance(ONBOARDING_TOKEN_TTL - SignedDuration::from_secs(1));
        assert!(
            rig.claim(&first_token).await.is_ok(),
            "one second before the end"
        );
        rig.advance(SignedDuration::from_secs(2));
        assert_eq!(
            rig.claim(&second_token).await.unwrap_err(),
            OnboardingError::Expired,
            "one second after the end"
        );
        assert!(!rig.accepted(second.invitation).await);
        assert_eq!(rig.user_of("second@example.test").await, None);

        let fresh = rig.onboarding_token(&second_invite).await;
        assert!(
            rig.claim(&fresh).await.is_ok(),
            "the link mints a new token"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn token_survives_kek_rotation_window() {
    bounded(async {
        let rig = Rig::new("onb_rotation").await;
        let (_, first_invite) = rig.member_invite("before@example.test").await;
        let token = rig.onboarding_token(&first_invite).await;
        rig.onboarding.subkeys.follow(&kek_state(
            "kek-a",
            Some("kek-b"),
            RewrapPhase::WaitingForInstances,
        ));
        assert!(
            rig.claim(&token).await.is_ok(),
            "a token sealed before the rotation starts opens during the wait"
        );

        let (_, second_invite) = rig.member_invite("lagging@example.test").await;
        let activated = rig.onboard(
            subkeys(
                &rig.keys,
                &kek_state("kek-b", Some("kek-b"), RewrapPhase::Rewrapping),
            ),
            HibpClient::new(&rig.http),
        );
        let sealed_under_new = activated.get_token(&second_invite).await.unwrap().token;
        assert!(
            rig.claim(&sealed_under_new).await.is_ok(),
            "an instance that still lists the target opens what the activated one sealed"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn tampered_or_foreign_token_rejected() {
    bounded(async {
        let rig = Rig::new("onb_tamper").await;
        let (link, invite) = rig.member_invite("tamper@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        let raw = URL_SAFE_NO_PAD.decode(token.expose()).unwrap();
        let mutated = |edit: &dyn Fn(&mut Vec<u8>)| {
            let mut bytes = raw.clone();
            edit(&mut bytes);
            SecretValue::new(URL_SAFE_NO_PAD.encode(bytes))
        };
        let mut bad = vec![
            secret(""),
            secret("!!not-base64!!"),
            secret(&"A".repeat(4000)),
            mutated(&|b| b.truncate(20)),
            mutated(&|b| b.push(0)),
        ];
        for index in [0, 11, 12, raw.len() / 2, raw.len() - 1] {
            bad.push(mutated(&|b| b[index] ^= 1));
        }
        for candidate in &bad {
            assert_eq!(
                rig.claim(candidate).await.unwrap_err(),
                OnboardingError::InvalidToken
            );
        }

        let forged = serde_json::json!({
            "invitation": link.invitation.to_string(),
            "expires_at_s": rig.fx.clock.now().as_second() + 600,
        });
        let unsigned = SecretValue::new(URL_SAFE_NO_PAD.encode(forged.to_string()));
        assert_eq!(
            rig.claim(&unsigned).await.unwrap_err(),
            OnboardingError::InvalidToken,
            "a well-formed payload without a valid seal"
        );

        let foreign = rig.onboard(
            subkeys(
                &ring(&["kek-a", "kek-b"]),
                &kek_state("kek-a", None, RewrapPhase::Idle),
            ),
            HibpClient::new(&rig.http),
        );
        let alien = foreign.get_token(&invite).await.unwrap().token;
        assert_eq!(
            rig.claim(&alien).await.unwrap_err(),
            OnboardingError::InvalidToken,
            "a token sealed by another deployment's KEK"
        );

        assert_eq!(
            rig.onboarding
                .get_token(&secret(&"x".repeat(43)))
                .await
                .unwrap_err(),
            OnboardingError::InvalidToken
        );
        assert_eq!(
            rig.onboarding
                .get_token(&secret("short"))
                .await
                .unwrap_err(),
            OnboardingError::InvalidToken
        );
        assert_eq!(
            rig.user_of("tamper@example.test").await,
            None,
            "nothing was claimed"
        );
        assert!(
            rig.claim(&token).await.is_ok(),
            "the genuine token still works"
        );
    })
    .await;
}

const PHC: &str = "$argon2id$v=19$m=19456,t=2,p=1$c29tZXNhbHRzb21lc2FsdA$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn password_policy_is_enforced_on_claim() {
    bounded(async {
        let rig = Rig::new("onb_policy").await;
        rig.settings(|s| {
            s.password_policy = PasswordPolicy {
                min_len: 8,
                hibp: false,
            }
        })
        .await;
        let (link, invite) = rig.member_invite("policy@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        let attempt = |password: String| {
            let token = token.clone();
            let rig = &rig;
            async move {
                rig.onboarding
                    .claim(token, SecretValue::new(password), &here())
                    .await
            }
        };
        assert_eq!(
            attempt("short".to_owned()).await.unwrap_err(),
            OnboardingError::PasswordRejected(PasswordRejection::TooShort { min: 8 })
        );
        assert_eq!(
            attempt("x".repeat(129)).await.unwrap_err(),
            OnboardingError::PasswordRejected(PasswordRejection::TooLong)
        );
        assert_eq!(rig.user_of("policy@example.test").await, None);
        assert!(!rig.accepted(link.invitation).await);
        assert!(
            attempt(BREACHED.to_owned()).await.is_ok(),
            "no breach check while the policy has it off"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn breached_password_is_refused_on_claim() {
    bounded(async {
        let stub = hibp_stub().await;
        let rig = Rig::new("onb_breach").await;
        let strict = rig.onboard(
            subkeys(&rig.keys, &kek_state("kek-a", None, RewrapPhase::Idle)),
            stub_client(&rig.http, &stub),
        );
        rig.settings(|s| {
            s.password_policy = PasswordPolicy {
                min_len: 8,
                hibp: true,
            }
        })
        .await;
        let (link, invite) = rig.member_invite("breach@example.test").await;
        let token = strict.get_token(&invite).await.unwrap().token;
        let claim = |password: String| {
            let (strict, token) = (&strict, token.clone());
            async move {
                strict
                    .claim(token, SecretValue::new(password), &here())
                    .await
            }
        };
        assert_eq!(
            claim(BREACHED.to_owned()).await.unwrap_err(),
            OnboardingError::Breached
        );
        assert_eq!(
            rig.user_of("breach@example.test").await,
            None,
            "a refusal consumes nothing"
        );
        assert!(!rig.accepted(link.invitation).await);
        assert!(
            claim(format!("{}-{}", Ulid::new(), Ulid::new()))
                .await
                .is_ok()
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invitations_are_rate_limited_per_actor() {
    bounded(async {
        let rig = Rig::with_invitation_limit("onb_rate_limit", 2).await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let other = rig.org_admin("oa2@example.test", rig.org()).await;
        for email in ["r1@example.test", "r2@example.test"] {
            rig.invite(&oa, Some(rig.team()), email, Role::Member)
                .await
                .unwrap();
        }
        let refused = rig
            .invite(&oa, Some(rig.team()), "r3@example.test", Role::Member)
            .await
            .unwrap_err();
        assert!(
            matches!(refused, OnboardingError::RateLimited { retry_after } if retry_after >= 1),
            "{refused:?}"
        );
        assert_eq!(
            rig.count("invitations").await,
            2,
            "the refused call stored nothing"
        );
        assert!(
            rig.delivery
                .sent()
                .iter()
                .all(|(to, _)| to != "r3@example.test"),
            "the refused call sent nothing"
        );
        rig.invite(&other, Some(rig.team()), "r4@example.test", Role::Member)
            .await
            .expect("the limit is per actor");
        let invalid = rig
            .invite(&other, Some(rig.team()), "not-an-address", Role::Member)
            .await
            .unwrap_err();
        assert!(
            matches!(invalid, OnboardingError::InvalidEmail(_)),
            "{invalid:?}"
        );
        rig.invite(&other, Some(rig.team()), "r5@example.test", Role::Member)
            .await
            .expect("a malformed request does not use up the limit");
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn team_admin_can_invite_only_into_own_team() {
    bounded(async {
        let rig = Rig::new("onb_team_admin").await;
        let other_team = rig.fx.h.team(rig.org(), "other").await;
        let lead = &rig.fx.admin;

        for (email, role) in [
            ("m1@example.test", Role::Member),
            ("v1@example.test", Role::Viewer),
            ("t1@example.test", Role::TeamAdmin),
        ] {
            assert!(
                rig.invite(lead, Some(rig.team()), email, role)
                    .await
                    .is_ok()
            );
        }
        assert_eq!(
            rig.invite(lead, Some(other_team), "m2@example.test", Role::Member)
                .await
                .unwrap_err(),
            OnboardingError::Forbidden,
            "another team of the same organization"
        );
        assert_eq!(
            rig.invite(lead, None, "o1@example.test", Role::OrgAdmin)
                .await
                .unwrap_err(),
            OnboardingError::Forbidden,
            "the organization level"
        );
        assert_eq!(
            rig.invite(lead, Some(rig.team()), "o2@example.test", Role::OrgAdmin)
                .await
                .unwrap_err(),
            OnboardingError::RoleAboveActor,
            "an organization role at a team"
        );
        assert_eq!(rig.count("invitations").await, 3);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_admin_cannot_invite_above_the_organization() {
    bounded(async {
        let rig = Rig::new("onb_ceiling").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        assert!(
            rig.invite(&oa, None, "boss@example.test", Role::OrgAdmin)
                .await
                .is_ok()
        );
        assert!(
            rig.invite(&oa, Some(rig.team()), "m@example.test", Role::Member)
                .await
                .is_ok()
        );
        for role in [
            Role::PlatformAdmin,
            Role::PlatformViewer,
            Role::BillingAdmin,
            Role::ProjectAdmin,
        ] {
            for team in [None, Some(rig.team())] {
                assert_eq!(
                    rig.invite(&oa, team, "esc@example.test", role)
                        .await
                        .unwrap_err(),
                    OnboardingError::InvalidRole,
                    "{role:?} {team:?}"
                );
            }
        }
        assert_eq!(
            rig.invite(&oa, Some(rig.team()), "esc@example.test", Role::OrgAdmin)
                .await
                .unwrap_err(),
            OnboardingError::RoleAboveActor
        );
        assert_eq!(
            rig.invite(&oa, None, "esc@example.test", Role::Member)
                .await
                .unwrap_err(),
            OnboardingError::RoleAboveActor
        );
        assert_eq!(rig.count("invitations").await, 2);
    })
    .await;
}

fn request(org: OrgId, team: Option<TeamId>) -> InviteRequest {
    InviteRequest {
        org,
        team,
        email: "x@example.test".to_owned(),
        role: Role::Member,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_admin_cannot_invite_into_another_organization() {
    bounded(async {
        let rig = Rig::new("onb_cross_org").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let globex = rig.fx.h.org("globex").await;
        let globex_team = rig.fx.h.team(globex, "ops").await;
        for asked in [
            request(globex, Some(globex_team)),
            request(globex, None),
            request(OrgId::new(Ulid::new()), None),
            request(rig.org(), Some(TeamId::new(Ulid::new()))),
        ] {
            assert_eq!(
                rig.onboarding.invite(&oa, asked.clone()).await.unwrap_err(),
                OnboardingError::Forbidden,
                "{asked:?}"
            );
        }
        assert_eq!(rig.count("invitations").await, 0);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn stated_organization_must_be_the_one_the_rows_say() {
    bounded(async {
        let rig = Rig::new("onb_mismatch").await;
        let globex = rig.fx.h.org("globex").await;
        let globex_team = rig.fx.h.team(globex, "ops").await;
        for asked in [
            request(rig.org(), Some(globex_team)),
            request(globex, Some(rig.team())),
        ] {
            assert_eq!(
                rig.onboarding
                    .invite(rig.root(), asked.clone())
                    .await
                    .unwrap_err(),
                OnboardingError::Forbidden,
                "{asked:?}"
            );
        }
        assert_eq!(
            rig.onboarding
                .invite(rig.root(), request(OrgId::new(Ulid::new()), None))
                .await
                .unwrap_err(),
            OnboardingError::NotFound,
            "only a platform administrator learns that an organization does not exist"
        );
        assert_eq!(rig.count("invitations").await, 0);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invitation_listing_is_scoped_to_what_the_actor_may_read() {
    bounded(async {
        let rig = Rig::new("onb_listing").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let globex = rig.fx.h.org("globex").await;
        let globex_admin = rig.org_admin("oa2@example.test", globex).await;
        rig.invite(&oa, None, "boss@example.test", Role::OrgAdmin)
            .await
            .unwrap();
        rig.invite(&oa, Some(rig.team()), "m@example.test", Role::Member)
            .await
            .unwrap();

        assert!(
            rig.onboarding
                .list(&globex_admin, rig.org())
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(rig.onboarding.list(&oa, rig.org()).await.unwrap().len(), 2);
        let lead_view = rig.onboarding.list(&rig.fx.admin, rig.org()).await.unwrap();
        assert!(
            lead_view.len() == 1 && lead_view.iter().all(|r| r.team == Some(rig.team())),
            "a team admin sees only the invitations of the own team"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invitations_can_only_be_revoked_or_changed_within_the_organization() {
    bounded(async {
        let rig = Rig::new("onb_scoped_writes").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let globex = rig.fx.h.org("globex").await;
        let globex_admin = rig.org_admin("oa2@example.test", globex).await;
        let mine = rig
            .invite(&oa, Some(rig.team()), "mine@example.test", Role::Member)
            .await
            .unwrap();
        let later = rig
            .fx
            .clock
            .now()
            .checked_add(SignedDuration::from_hours(1))
            .unwrap();

        assert_eq!(
            rig.onboarding
                .revoke(&globex_admin, mine.invitation)
                .await
                .unwrap_err(),
            OnboardingError::Forbidden
        );
        assert_eq!(
            rig.onboarding
                .update(&globex_admin, mine.invitation, later, Role::Viewer)
                .await
                .unwrap_err(),
            OnboardingError::Forbidden
        );
        assert_eq!(
            rig.onboarding
                .revoke(rig.root(), InvitationId::new(Ulid::new()))
                .await
                .unwrap_err(),
            OnboardingError::NotFound
        );
        assert_eq!(
            rig.onboarding
                .revoke(&oa, InvitationId::new(Ulid::new()))
                .await
                .unwrap_err(),
            OnboardingError::Forbidden,
            "an unknown id looks like a foreign one"
        );
        rig.onboarding.revoke(&oa, mine.invitation).await.unwrap();
        assert_eq!(
            rig.onboarding
                .revoke(&oa, mine.invitation)
                .await
                .unwrap_err(),
            OnboardingError::NotFound,
            "a revoked invitation is no longer pending"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invitation_updates_obey_the_role_ceiling_and_expiry() {
    bounded(async {
        let rig = Rig::new("onb_update").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let mine = rig
            .invite(&oa, Some(rig.team()), "mine@example.test", Role::Member)
            .await
            .unwrap();
        let later = rig
            .fx
            .clock
            .now()
            .checked_add(SignedDuration::from_hours(1))
            .unwrap();

        for role in [Role::PlatformAdmin, Role::BillingAdmin] {
            assert_eq!(
                rig.onboarding
                    .update(&oa, mine.invitation, later, role)
                    .await
                    .unwrap_err(),
                OnboardingError::InvalidRole
            );
        }
        assert_eq!(
            rig.onboarding
                .update(&rig.fx.admin, mine.invitation, later, Role::OrgAdmin)
                .await
                .unwrap_err(),
            OnboardingError::RoleAboveActor
        );
        assert_eq!(
            rig.onboarding
                .update(&oa, mine.invitation, rig.fx.clock.now(), Role::Viewer)
                .await
                .unwrap_err(),
            OnboardingError::InvalidExpiry
        );
        rig.onboarding
            .update(&oa, mine.invitation, later, Role::Viewer)
            .await
            .unwrap();
        let rows = rig.onboarding.list(&oa, rig.org()).await.unwrap();
        let row = rows.iter().find(|r| r.id == mine.invitation).unwrap();
        assert_eq!((row.role, row.expires_at), (Role::Viewer, later));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn replayed_token_and_link_are_refused_after_the_claim() {
    bounded(async {
        let rig = Rig::new("onb_replay").await;
        let (_, invite) = rig.member_invite("done@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        rig.claim(&token).await.unwrap();
        let done = rig.user_of("done@example.test").await.unwrap();
        let claimed = rig.password_hash(done).await;
        let users = rig.count("users").await;

        assert_eq!(
            rig.claim(&token).await.unwrap_err(),
            OnboardingError::AlreadyAccepted
        );
        assert_eq!(
            rig.onboarding.get_token(&invite).await.unwrap_err(),
            OnboardingError::AlreadyAccepted
        );
        assert_eq!(rig.password_hash(done).await, claimed);
        assert_eq!(rig.count("users").await, users);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revoked_invitation_cannot_be_claimed() {
    bounded(async {
        let rig = Rig::new("onb_revoked_claim").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let (gone, invite) = rig.member_invite("gone@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        rig.onboarding.revoke(&oa, gone.invitation).await.unwrap();
        assert_eq!(
            rig.claim(&token).await.unwrap_err(),
            OnboardingError::Revoked
        );
        assert_eq!(rig.user_of("gone@example.test").await, None);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revoked_invitation_gets_no_token() {
    bounded(async {
        let rig = Rig::new("onb_revoked_token").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let (gone, invite) = rig.member_invite("gone@example.test").await;
        rig.onboarding.revoke(&oa, gone.invitation).await.unwrap();
        assert_eq!(
            rig.onboarding.get_token(&invite).await.unwrap_err(),
            OnboardingError::Revoked
        );
    })
    .await;
}

/// An invitation that expires ten minutes from now, with a token minted while it was alive.
async fn soon_expiring(rig: &Rig) -> (InvitationCreated, SecretValue, SecretValue) {
    let oa = rig.org_admin("oa@example.test", rig.org()).await;
    let (link, invite) = rig.member_invite("late@example.test").await;
    let soon = rig
        .fx
        .clock
        .now()
        .checked_add(SignedDuration::from_mins(10))
        .unwrap();
    rig.onboarding
        .update(&oa, link.invitation, soon, Role::Member)
        .await
        .unwrap();
    let token = rig.onboarding_token(&invite).await;
    rig.advance(SignedDuration::from_mins(11));
    (link, invite, token)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn expired_invitation_cannot_be_claimed_with_a_live_token() {
    bounded(async {
        let rig = Rig::new("onb_expired_claim").await;
        let (_, _, token) = soon_expiring(&rig).await;
        assert_eq!(
            rig.claim(&token).await.unwrap_err(),
            OnboardingError::Expired,
            "the onboarding token is alive but the invitation is not"
        );
        assert_eq!(rig.user_of("late@example.test").await, None);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn expired_invitation_gets_no_token() {
    bounded(async {
        let rig = Rig::new("onb_expired_token").await;
        let (_, invite, _) = soon_expiring(&rig).await;
        assert_eq!(
            rig.onboarding.get_token(&invite).await.unwrap_err(),
            OnboardingError::Expired
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sso_enforced_org_gets_sso_link() {
    bounded(async {
        let rig = Rig::new("onb_sso").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        rig.policy(true).await;
        let invitations = rig.count("invitations").await;
        rig.provider_of(None, ProviderMode::Active).await;
        rig.provider(ProviderMode::Shadow).await;
        let provider = rig.provider(ProviderMode::Active).await;
        rig.invite(&oa, Some(rig.team()), "sso@example.test", Role::Member)
            .await
            .unwrap();
        let url = Url::parse(rig.delivery.link_to("sso@example.test").expose()).unwrap();
        assert_eq!(url.path(), format!("/auth/v1/oidc/{provider}/login"));
        assert_eq!(
            url.query(),
            None,
            "no invitation token travels in the sign-in link"
        );
        assert_eq!(rig.count("invitations").await, invitations + 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sso_enforced_org_issues_no_onboarding_token() {
    bounded(async {
        let rig = Rig::new("onb_sso_get_token").await;
        let (_, invite) = rig.member_invite("before@example.test").await;
        rig.policy(true).await;
        assert_eq!(
            rig.onboarding.get_token(&invite).await.unwrap_err(),
            OnboardingError::PolicyRequiresSso
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn token_minted_before_sso_enforcement_cannot_set_a_password() {
    bounded(async {
        let rig = Rig::new("onb_sso_claim").await;
        let (_, invite) = rig.member_invite("before@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        rig.policy(true).await;
        assert_eq!(
            rig.claim(&token).await.unwrap_err(),
            OnboardingError::PolicyRequiresSso
        );
        assert_eq!(rig.user_of("before@example.test").await, None);

        rig.policy(false).await;
        assert!(
            rig.claim(&token).await.is_ok(),
            "the open policy lets it through again"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn onboarding_secrets_never_logged_or_debug_printed() {
    bounded(async {
        let logs = LogBuf::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .finish();
        let _guard = set_thread_default(subscriber);
        let rig = Rig::new("onb_no_logging").await;
        let (link, invite) = rig.member_invite("quiet@example.test").await;
        let token = rig.onboarding.get_token(&invite).await.unwrap();
        let refused = rig.claim(&secret("x")).await;
        let session = rig.claim(&token.token).await.unwrap();
        let phc = rig
            .password_hash(rig.user_of("quiet@example.test").await.unwrap())
            .await
            .unwrap();

        let text = logs.text();
        assert!(text.contains("invitation_claimed"), "the claim is logged");
        let rendered = format!("{link:?} {token:?} {refused:?} {session:?}");
        for secret_text in [
            invite.expose(),
            token.token.expose(),
            session.session_id.expose(),
            session.csrf.expose(),
            PASSWORD,
            phc.as_str(),
        ] {
            for (place, haystack) in [("logs", &text), ("debug", &rendered)] {
                assert!(
                    !haystack.contains(secret_text),
                    "a secret leaked into the {place}"
                );
            }
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn onboarding_secrets_never_stored_beyond_hashes() {
    bounded(async {
        let rig = Rig::new("onb_no_storing").await;
        let (link, invite) = rig.member_invite("quiet@example.test").await;
        let token = rig.onboarding.get_token(&invite).await.unwrap();
        let session = rig.claim(&token.token).await.unwrap();
        let phc = rig
            .password_hash(rig.user_of("quiet@example.test").await.unwrap())
            .await
            .unwrap();

        let stored = rig.recorded_text().await;
        assert!(
            stored.contains("invitation.claim") || stored.contains(&link.invitation.to_string())
        );
        for secret_text in [
            invite.expose(),
            token.token.expose(),
            session.session_id.expose(),
            session.csrf.expose(),
            PASSWORD,
            phc.as_str(),
        ] {
            assert!(
                !stored.contains(secret_text),
                "a secret reached the audit log or outbox"
            );
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn another_scopes_provider_is_not_an_organizations_sign_in() {
    bounded(async {
        let rig = Rig::new("onb_sso_scope").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        rig.policy(true).await;
        let (users, invitations) = (rig.count("users").await, rig.count("invitations").await);
        rig.provider_of(None, ProviderMode::Active).await;
        assert_eq!(
            rig.invite(&oa, Some(rig.team()), "sso@example.test", Role::Member)
                .await
                .unwrap_err(),
            OnboardingError::SsoUnavailable
        );
        assert_eq!(
            (rig.count("users").await, rig.count("invitations").await),
            (users, invitations)
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn shadow_provider_is_not_an_organizations_sign_in() {
    bounded(async {
        let rig = Rig::new("onb_sso_shadow").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        rig.policy(true).await;
        rig.provider(ProviderMode::Shadow).await;
        assert_eq!(
            rig.invite(&oa, Some(rig.team()), "sso@example.test", Role::Member)
                .await
                .unwrap_err(),
            OnboardingError::SsoUnavailable,
            "a shadow provider cannot sign anyone in"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn token_sealed_for_another_purpose_is_rejected() {
    bounded(async {
        use aes_gcm::aead::{Aead, KeyInit, Payload};
        use aes_gcm::{Aes256Gcm, Key, Nonce};
        let rig = Rig::new("onb_purpose").await;
        let (link, _) = rig.member_invite("purpose@example.test").await;
        let payload = serde_json::json!({
            "invitation": link.invitation.to_string(),
            "expires_at_s": rig.fx.clock.now().as_second() + 600,
        })
        .to_string();
        let sealed_for = |purpose: SubkeyPurpose| {
            let key = rig
                .keys
                .derive_subkey(&KekId("kek-a".to_owned()), purpose)
                .unwrap();
            let mut nonce = [0_u8; 12];
            OsRng.fill_bytes(&mut nonce);
            let body = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key.as_slice()))
                .encrypt(
                    Nonce::from_slice(&nonce),
                    Payload {
                        msg: payload.as_bytes(),
                        aad: b"litellm-onboarding-v1",
                    },
                )
                .unwrap();
            SecretValue::new(URL_SAFE_NO_PAD.encode([nonce.as_slice(), &body].concat()))
        };
        assert_eq!(
            rig.claim(&sealed_for(SubkeyPurpose::UiPluginToken))
                .await
                .unwrap_err(),
            OnboardingError::InvalidToken,
            "a token sealed with another purpose's subkey"
        );
        assert!(
            rig.claim(&sealed_for(SubkeyPurpose::Onboarding))
                .await
                .is_ok(),
            "the same construction with the onboarding subkey opens"
        );
    })
    .await;
}

fn hard_limit(users: i64) -> LimitContext {
    LimitContext {
        point: LimitPoint::ControlledJit,
        limits: Some(Limits {
            max_users: Some(u64::try_from(users).unwrap()),
            ..Limits::default()
        }),
        auto_router_entitled: false,
        audit_id: EventId::new(Ulid::new()),
        alert_id: EventId::new(Ulid::new()),
    }
}

fn rand_hash() -> [u8; 32] {
    let mut hash = [0_u8; 32];
    OsRng.fill_bytes(&mut hash);
    hash
}

async fn repo_invitation(rig: &Rig, email: &str) -> InvitationId {
    let new = NewInvitation {
        id: InvitationId::new(Ulid::new()),
        org: rig.org(),
        team: Some(rig.team()),
        email: email.to_owned(),
        role: Role::Member,
        token_sha256: rand_hash(),
        expires_at: rig.fx.clock.now().checked_add(INVITATION_TTL).unwrap(),
    };
    rig.repo().create(&audit(), &new).await.unwrap()
}

async fn repo_claim(
    rig: &Rig,
    invitation: InvitationId,
    limit: &LimitContext,
) -> Result<(), ClaimError> {
    let claim = InvitationClaim {
        invitation,
        user: UserId::new(Ulid::new()),
        membership: MembershipId::new(Ulid::new()),
    };
    rig.repo()
        .claim(&audit(), rig.fx.clock.now(), &claim, PHC, limit)
        .await
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invite_responses_do_not_depend_on_whether_the_address_has_an_account() {
    bounded(async {
        let rig = Rig::new("onb_same_shape").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let globex = rig.fx.h.org("globex").await;
        let globex_team = rig.fx.h.team(globex, "ops").await;
        let bob = rig.fx.h.user("bob@globex.test", None).await;
        rig.fx
            .h
            .member(bob, globex, Some(globex_team), Role::Member)
            .await;
        let (users, seats) = (rig.count("users").await, rig.user_seats().await);

        let addresses = [
            "dev@example.test",
            "bob@globex.test",
            "root@example.test",
            "OA@example.test",
            "nobody@nowhere.test",
        ];
        let shape = |link: &SecretValue| {
            let url = Url::parse(link.expose()).unwrap();
            let query = url
                .query_pairs()
                .map(|(k, v)| (k.into_owned(), v.len()))
                .collect::<Vec<_>>();
            (url.path().to_owned(), query)
        };
        let mut shapes = Vec::new();
        for email in addresses {
            let link = rig
                .invite(&oa, Some(rig.team()), email, Role::Member)
                .await
                .unwrap_or_else(|e| panic!("{email}: {e:?}"));
            let delivered = rig.delivery.link_to(email);
            let token = query_of(&delivered, "invite");
            shapes.push(shape(&delivered));
            let listed = rig.onboarding.list(&oa, rig.org()).await.unwrap();
            assert!(
                listed.iter().any(|r| r.id == link.invitation),
                "{email} is listed"
            );
            assert!(
                rig.onboarding.get_token(&token).await.is_ok(),
                "{email} gets a token"
            );
            let later = rig
                .fx
                .clock
                .now()
                .checked_add(SignedDuration::from_hours(1))
                .unwrap();
            rig.onboarding
                .update(&oa, link.invitation, later, Role::Viewer)
                .await
                .unwrap_or_else(|e| panic!("{email}: {e:?}"));
            rig.onboarding
                .revoke(&oa, link.invitation)
                .await
                .unwrap_or_else(|e| panic!("{email}: {e:?}"));
        }
        assert!(shapes.windows(2).all(|pair| pair[0] == pair[1]));
        assert_eq!(
            (rig.count("users").await, rig.user_seats().await),
            (users, seats),
            "inviting, listing and revoking touch no account and no seat"
        );

        let platform = rig
            .onboarding
            .invite(
                rig.root(),
                request_for(rig.org(), Some(rig.team()), "bob@globex.test"),
            )
            .await;
        assert!(
            platform.is_ok(),
            "a platform administrator gets the same answer"
        );
    })
    .await;
}

fn request_for(org: OrgId, team: Option<TeamId>, email: &str) -> InviteRequest {
    InviteRequest {
        org,
        team,
        email: email.to_owned(),
        role: Role::Member,
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn placeholder_and_malformed_addresses_cannot_be_invited() {
    bounded(async {
        let rig = Rig::new("onb_placeholder").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let before = rig.count("invitations").await;
        assert_eq!(
            rig.invite(&oa, Some(rig.team()), "01abc@jit.invalid", Role::Member)
                .await
                .unwrap_err(),
            OnboardingError::InvalidEmail(InviteEmailRejection::Placeholder)
        );
        assert_eq!(
            rig.invite(&oa, Some(rig.team()), "no-at-sign", Role::Member)
                .await
                .unwrap_err(),
            OnboardingError::InvalidEmail(InviteEmailRejection::Malformed)
        );
        assert_eq!(rig.count("invitations").await, before);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn several_organizations_can_invite_one_address_at_once() {
    bounded(async {
        let rig = Rig::new("onb_two_orgs").await;
        let globex = rig.fx.h.org("globex").await;
        let globex_team = rig.fx.h.team(globex, "ops").await;
        rig.directory.reload().await.unwrap();
        let first = rig.member_invite("both@example.test").await;
        let second = rig
            .onboarding
            .invite(
                rig.root(),
                request_for(globex, Some(globex_team), "both@example.test"),
            )
            .await;
        assert!(second.is_ok());
        assert!(rig.onboarding.get_token(&first.1).await.is_ok());
    })
    .await;
}

/// The token of an invitation for `email`, minted while no account holds the address.
async fn pending_claim(rig: &Rig, email: &str) -> (InvitationCreated, SecretValue) {
    let (link, invite) = rig.member_invite(email).await;
    let token = rig.onboarding_token(&invite).await;
    (link, token)
}

/// Claiming for an address an account holds is refused, the account is left as it was and the
/// invitation stays pending.
async fn assert_claim_refused_for(rig: &Rig, email: &str, holder: UserId) {
    let (link, token) = pending_claim(rig, email).await;
    let before = (
        rig.password_hash(holder).await,
        rig.memberships(holder).await,
        rig.count("users").await,
        rig.user_seats().await,
        rig.count("identities").await,
    );
    assert_eq!(
        rig.claim(&token).await.unwrap_err(),
        OnboardingError::AccountExists
    );
    let after = (
        rig.password_hash(holder).await,
        rig.memberships(holder).await,
        rig.count("users").await,
        rig.user_seats().await,
        rig.count("identities").await,
    );
    assert_eq!(after, before);
    assert!(!rig.accepted(link.invitation).await);
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_an_address_that_has_a_password_account() {
    bounded(async {
        let rig = Rig::new("onb_has_password").await;
        let victim = rig.fx.owner;
        rig.logins
            .set_password(&audit(), victim, "$argon2id$existing")
            .await
            .unwrap();
        assert_claim_refused_for(&rig, "dev@example.test", victim).await;
        assert_eq!(
            rig.password_hash(victim).await.as_deref(),
            Some("$argon2id$existing")
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_an_address_of_a_password_less_account() {
    bounded(async {
        let rig = Rig::new("onb_no_password").await;
        assert_claim_refused_for(&rig, "dev@example.test", rig.fx.owner).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_an_address_with_an_identity_link() {
    bounded(async {
        let rig = Rig::new("onb_linked").await;
        let provider = rig.provider(ProviderMode::Active).await;
        let linked = rig.fx.h.user("linked@example.test", None).await;
        rig.link(linked, provider).await;
        assert_claim_refused_for(&rig, "linked@example.test", linked).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_a_provider_managed_address() {
    bounded(async {
        let rig = Rig::new("onb_managed").await;
        let provider = rig.provider(ProviderMode::Active).await;
        let managed = rig.fx.h.user("managed@example.test", None).await;
        sqlx::query!(
            "UPDATE users SET managed_by_provider_id = $2 WHERE id = $1",
            to_uuid(managed.ulid()),
            to_uuid(provider.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_claim_refused_for(&rig, "managed@example.test", managed).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_a_disabled_accounts_address() {
    bounded(async {
        let rig = Rig::new("onb_disabled").await;
        let parked = rig.fx.h.user("parked@example.test", None).await;
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(parked.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_claim_refused_for(&rig, "parked@example.test", parked).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_a_platform_administrators_address() {
    bounded(async {
        let rig = Rig::new("onb_platform").await;
        let admin = rig
            .fx
            .h
            .user("admin2@example.test", Some(Role::PlatformAdmin))
            .await;
        assert_claim_refused_for(&rig, "admin2@example.test", admin).await;
        assert_eq!(
            rig.memberships(admin).await,
            Vec::<(String, Option<Ulid>)>::new()
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_the_address_of_another_organizations_member() {
    bounded(async {
        let rig = Rig::new("onb_other_org").await;
        let globex = rig.fx.h.org("globex").await;
        let globex_team = rig.fx.h.team(globex, "ops").await;
        let bob = rig.fx.h.user("bob@globex.test", None).await;
        rig.fx
            .h
            .member(bob, globex, Some(globex_team), Role::Member)
            .await;
        assert_claim_refused_for(&rig, "bob@globex.test", bob).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_deleted_accounts_address_can_be_claimed_afresh() {
    bounded(async {
        let rig = Rig::new("onb_deleted_account").await;
        let gone = rig.fx.h.user("gone@example.test", None).await;
        sqlx::query!(
            "UPDATE users SET deleted_at = now() WHERE id = $1",
            to_uuid(gone.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let (_, token) = pending_claim(&rig, "gone@example.test").await;
        rig.claim(&token).await.unwrap();
        let fresh = rig.user_of("gone@example.test").await.unwrap();
        assert_ne!(fresh, gone);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrent_claims_for_one_address_create_one_account() {
    bounded(async {
        let rig = Rig::new("onb_same_address").await;
        let other_team = rig.fx.h.team(rig.org(), "other").await;
        let users = rig.count("users").await;
        let (first, first_token) = pending_claim(&rig, "dup@example.test").await;
        let second = rig
            .invite(
                rig.root(),
                Some(other_team),
                "dup@example.test",
                Role::Member,
            )
            .await
            .unwrap();
        let second_token = rig
            .onboarding_token(&query_of(
                &rig.delivery.link_to("dup@example.test"),
                "invite",
            ))
            .await;
        let (a, b) = tokio::join!(rig.claim(&first_token), rig.claim(&second_token));
        let results = [a, b];
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
        assert!(
            results
                .iter()
                .filter_map(|r| r.as_ref().err())
                .all(|e| *e == OnboardingError::AccountExists)
        );
        assert_eq!(rig.count("users").await, users + 1);
        let user = rig.user_of("dup@example.test").await.unwrap();
        assert_eq!(rig.memberships(user).await.len(), 1);
        let accepted = [
            rig.accepted(first.invitation).await,
            rig.accepted(second.invitation).await,
        ];
        assert_eq!(
            accepted.iter().filter(|a| **a).count(),
            1,
            "the loser stays pending"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_full_hard_user_limit_refuses_the_claim_and_leaves_nothing() {
    bounded(async {
        let rig = Rig::new("onb_limit").await;
        let invitation = repo_invitation(&rig, "full@example.test").await;
        let seats = rig.user_seats().await;
        let users = rig.count("users").await;
        let outcome = repo_claim(&rig, invitation, &hard_limit(seats)).await;
        assert!(
            matches!(outcome, Err(ClaimError::LicenseLimit(_))),
            "{outcome:?}"
        );
        assert_eq!(
            (rig.count("users").await, rig.user_seats().await),
            (users, seats),
            "no user row and no seat"
        );
        assert!(
            !rig.accepted(invitation).await,
            "the invitation stays pending"
        );
        assert!(
            repo_claim(&rig, invitation, &hard_limit(seats + 1))
                .await
                .is_ok()
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invitations_are_not_limited_by_seats_and_claims_are() {
    bounded(async {
        let rig = Rig::new("onb_invite_unlimited").await;
        let seats = rig.user_seats().await;
        let before = rig.count("invitations").await;
        for i in 0..3 {
            repo_invitation(&rig, &format!("many{i}@example.test")).await;
        }
        assert_eq!(rig.count("invitations").await, before + 3);
        assert_eq!(rig.user_seats().await, seats);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrent_claims_never_cross_the_user_limit() {
    bounded(async {
        let rig = Rig::new("onb_limit_race").await;
        let seats = rig.user_seats().await;
        let users = rig.count("users").await;
        let mut invitations = Vec::new();
        for i in 0..5 {
            invitations.push(repo_invitation(&rig, &format!("race{i}@example.test")).await);
        }
        let limits: Vec<LimitContext> = invitations.iter().map(|_| hard_limit(seats + 1)).collect();
        let attempts = invitations
            .iter()
            .zip(&limits)
            .map(|(id, limit)| repo_claim(&rig, *id, limit));
        let results = join_all(attempts).await;
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
        assert!(
            results
                .iter()
                .filter_map(|r| r.as_ref().err())
                .all(|e| matches!(e, ClaimError::LicenseLimit(_)))
        );
        assert_eq!(rig.count("users").await, users + 1);
        assert_eq!(rig.user_seats().await, seats + 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revoke_only_voids_the_invitation() {
    bounded(async {
        let rig = Rig::new("onb_revoke_void").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let (users, seats) = (rig.count("users").await, rig.user_seats().await);
        let (link, token) = pending_claim(&rig, "void@example.test").await;
        rig.onboarding.revoke(&oa, link.invitation).await.unwrap();
        assert_eq!(
            rig.claim(&token).await.unwrap_err(),
            OnboardingError::Revoked
        );
        assert_eq!(
            (rig.count("users").await, rig.user_seats().await),
            (users, seats)
        );
        assert_eq!(rig.user_of("void@example.test").await, None);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_is_refused_when_the_organization_was_deleted_after_the_invitation() {
    bounded(async {
        let rig = Rig::new("onb_org_deleted").await;
        let (_, token) = pending_claim(&rig, "late@example.test").await;
        sqlx::query!(
            "UPDATE organizations SET deleted_at = now() WHERE id = $1",
            to_uuid(rig.org().ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        rig.directory.reload().await.unwrap();
        assert_eq!(
            rig.claim(&token).await.unwrap_err(),
            OnboardingError::InvalidToken
        );
        assert_eq!(rig.user_of("late@example.test").await, None);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_is_refused_when_the_team_was_deleted_after_the_invitation() {
    bounded(async {
        let rig = Rig::new("onb_team_deleted").await;
        let (_, token) = pending_claim(&rig, "late@example.test").await;
        sqlx::query!(
            "UPDATE teams SET deleted_at = now() WHERE id = $1",
            to_uuid(rig.team().ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            rig.claim(&token).await.unwrap_err(),
            OnboardingError::InvalidToken
        );
        assert_eq!(rig.user_of("late@example.test").await, None);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_grants_no_verified_identity_or_domain_ownership() {
    bounded(async {
        let rig = Rig::new("onb_no_identity").await;
        let provider = rig.provider(ProviderMode::Active).await;
        let (_, token) = pending_claim(&rig, "plain@example.test").await;
        rig.claim(&token).await.unwrap();
        let user = rig.user_of("plain@example.test").await.unwrap();

        assert_eq!(rig.count("identities").await, 0);
        assert_eq!(rig.count("domains").await, 0, "an invitation verifies no domain");
        let row = sqlx::query!(
            "SELECT platform_role, managed_by_provider_id, home_org_id, status FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            (row.platform_role, row.managed_by_provider_id, row.home_org_id, row.status.as_str()),
            (None, None, Some(to_uuid(rig.org().ulid())), "active")
        );
        let lookup = rig
            .logins
            .login_facts(provider, "fresh-subject", Some("plain@example.test"))
            .await
            .unwrap();
        assert_eq!(lookup.linked, None, "no identity is linked by the address");
        assert_eq!(lookup.verified_domain_org, None);
        assert!(!lookup.user_is_platform_admin);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn the_link_goes_to_the_invited_address_and_never_back_to_the_inviter() {
    bounded(async {
        let rig = Rig::new("onb_delivery").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let created = rig
            .invite(&oa, Some(rig.team()), "Carol@Example.test", Role::Member)
            .await
            .unwrap();
        let sent = rig.delivery.sent();
        assert_eq!(sent.len(), 1);
        assert_eq!(
            sent[0].0, "carol@example.test",
            "only the invited address receives it"
        );
        let token = query_of(&sent[0].1, "invite");

        let rendered = format!("{created:?}");
        assert!(
            !rendered.contains(token.expose()),
            "the answer carries no token"
        );
        assert!(
            !rendered.contains("/ui/onboarding"),
            "the answer carries no link"
        );
        assert_eq!(
            (
                created.email.as_str(),
                created.org,
                created.team,
                created.role
            ),
            (
                "carol@example.test",
                rig.org(),
                Some(rig.team()),
                Role::Member
            )
        );
        let listed = rig.onboarding.list(&oa, rig.org()).await.unwrap();
        assert!(
            !format!("{listed:?}").contains(token.expose()),
            "the listing carries no token either"
        );
        let stored = rig.recorded_text().await;
        assert!(
            !stored.contains(token.expose()),
            "nothing stored keeps the token"
        );
        assert!(rig.onboarding.get_token(&token).await.is_ok());
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_failed_delivery_fails_the_invite_and_removes_the_invitation() {
    bounded(async {
        let rig = Rig::new("onb_delivery_fails").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let before = rig.count("invitations").await;
        rig.delivery.failing(true);
        let outcome = rig
            .invite(&oa, Some(rig.team()), "lost@example.test", Role::Member)
            .await;
        assert_eq!(outcome.unwrap_err(), OnboardingError::DeliveryFailed);
        assert_eq!(
            rig.count("invitations").await,
            before,
            "no invitation survives"
        );
        assert!(rig.delivery.sent().is_empty());
        assert_eq!(rig.audits("invitation.undelivered").await, 1);

        rig.delivery.failing(false);
        assert!(
            rig.invite(&oa, Some(rig.team()), "lost@example.test", Role::Member)
                .await
                .is_ok(),
            "the address can be invited again"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_full_hard_user_limit_refuses_the_claim_through_the_application() {
    bounded(async {
        let rig = Rig::new("onb_app_limit").await;
        let (link, token) = pending_claim(&rig, "full@example.test").await;
        let seats = rig.user_seats().await;
        let users = rig.count("users").await;
        rig.grant_limits(json!({"max_users": seats})).await;
        assert_eq!(
            rig.claim(&token).await.unwrap_err(),
            OnboardingError::LicenseLimit
        );
        assert_eq!(rig.count("users").await, users, "no user row");
        assert_eq!(rig.user_seats().await, seats);
        assert!(
            !rig.accepted(link.invitation).await,
            "the invitation stays pending"
        );
    })
    .await;
}

/// What the invitation acceptance and re-send tests (`app::admin::invitation_accept`) need of the
/// rig.
impl Rig {
    pub(in crate::app) fn onboarding(&self) -> &Onb {
        &self.onboarding
    }

    pub(in crate::app) fn delivered(&self) -> Vec<(String, SecretValue)> {
        self.delivery.sent()
    }

    pub(in crate::app) fn delivery_fails(&self, fail: bool) {
        self.delivery.failing(fail);
    }

    pub(in crate::app) fn delivered_token(&self, email: &str) -> SecretValue {
        query_of(&self.delivery.link_to(email), "invite")
    }

    pub(in crate::app) async fn invite_member(
        &self,
        actor: &Actor,
        team: Option<TeamId>,
        email: &str,
        role: Role,
    ) -> Result<InvitationCreated, OnboardingError> {
        self.invite(actor, team, email, role).await
    }

    pub(in crate::app) async fn org_admin_actor(&self, email: &str) -> Actor {
        self.org_admin(email, self.org()).await
    }

    pub(in crate::app) async fn was_accepted(&self, invitation: InvitationId) -> bool {
        self.accepted(invitation).await
    }

    pub(in crate::app) async fn membership_rows(
        &self,
        user: UserId,
    ) -> Vec<(String, Option<Ulid>)> {
        self.memberships(user).await
    }

    pub(in crate::app) async fn password_of(&self, user: UserId) -> Option<String> {
        self.password_hash(user).await
    }

    pub(in crate::app) async fn count_of(&self, table: &str) -> i64 {
        self.count(table).await
    }

    pub(in crate::app) async fn set_sso_enforced(&self, enforced: bool) {
        self.policy(enforced).await;
    }

    pub(in crate::app) async fn recorded(&self) -> String {
        self.recorded_text().await
    }

    pub(in crate::app) fn advance_clock(&self, by: SignedDuration) {
        self.advance(by);
    }

    pub(in crate::app) async fn issue_session(
        &self,
        user: UserId,
        verified_email: Option<&str>,
    ) -> SecretValue {
        self.sessions
            .issue_asserting(
                user,
                verified_email.map(|_| IdentityProviderId::new(Ulid::new())),
                verified_email.map(str::to_owned),
                &here(),
            )
            .await
            .unwrap()
            .session_id
    }
}
