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
use litellm_app::auth::{AuthError, RequestContext};
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::local::{LocalLogin, LoginError, LoginResult};
use litellm_app::identity::onboarding::{
    INVITATION_TTL, InvitationLink, InviteRequest, ONBOARDING_TOKEN_TTL, Onboarding,
    OnboardingError,
};
use litellm_app::identity::sessions::{IssuedSession, Sessions};
use litellm_app::license::LicenseHandle;
use litellm_domain::authz::Role;
use litellm_domain::identity::login::{InviteEmailRejection, OrgAuthPolicy};
use litellm_domain::identity::mapping::RoleSync;
use litellm_domain::identity::password::{PasswordPolicy, PasswordRejection};
use litellm_domain::identity::provider::ProviderKind;
use litellm_domain::ids::{
    EventId, IdentityProviderId, InvitationId, MembershipId, OrgId, TeamId, UserId,
};
use litellm_domain::keys::hash_token;
use litellm_domain::license::limits::{LimitPoint, Limits};
use litellm_infra_http::{HttpClients, HttpConfig, UrlPolicy};
use litellm_infra_identity::{Argon2Hasher, HibpClient};
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::invitations::PgInvitationRepo;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_redis::{KeySpace, RedisFlowStore, RedisLoginThrottle, RedisSessionStore};
use litellm_infra_secrets::{KeyRing, KeyRingSubkeys};
use litellm_ports::clock::Clock;
use litellm_ports::identity::{
    ClaimError, IdentityRepo, IdentityRepoError, InvitationClaim, InvitationRepo, LoginRepo,
    NewInvitation, NewProvider, ProviderDraft, ProviderMode,
};
use litellm_ports::license::LimitContext;
use litellm_ports::secrets::{KekId, KekState, RewrapPhase, SubkeyPurpose};
use litellm_ports::sessions::SessionHash;
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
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
const BASE: &str = "https://gw.example.test";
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

fn kek_state(active: &str, target: Option<&str>, phase: RewrapPhase) -> KekState {
    KekState {
        active: KekId(active.to_owned()),
        target: target.map(|t| KekId(t.to_owned())),
        phase,
    }
}

fn subkeys(ring: &Arc<KeyRing>, state: &KekState) -> KeyRingSubkeys {
    KeyRingSubkeys::new(Arc::clone(ring), state)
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
) -> Onb {
    Onboarding {
        invitations: PgInvitationRepo::new(&fx.h.pools),
        tenancy: PgTenancyRepo::new(&fx.h.pools),
        hasher: Argon2Hasher::new(),
        breached,
        sessions: Arc::clone(sessions),
        subkeys,
        clock: fx.clock.clone(),
        ids: UlidGen,
        license: LicenseHandle::new().0,
        public_base_url: Url::parse(BASE).unwrap(),
    }
}

struct Rig {
    fx: Fx,
    _redis: TestRedis,
    identity: PgIdentityRepo,
    logins: PgLoginRepo,
    directory: IdentityDirectory<PgIdentityRepo>,
    http: HttpClients,
    sessions: Arc<Sess>,
    login: Login,
    keys: Arc<KeyRing>,
    onboarding: Onb,
}

impl Rig {
    async fn new(case: &str) -> Rig {
        let fx = fixture(case).await;
        let redis = TestRedis::new(case).unwrap();
        let identity = PgIdentityRepo::new(&fx.h.pools);
        let logins = PgLoginRepo::new(&fx.h.pools);
        let directory = IdentityDirectory::load(identity.clone()).await.unwrap();
        let http = HttpClients::new(HttpConfig::default()).unwrap();
        let client = connect(&redis).await;
        let key_space = || KeySpace::new(redis.prefix());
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
        let onboarding = build_onboarding(
            &fx,
            &sessions,
            subkeys(&keys, &kek_state("kek-a", None, RewrapPhase::Idle)),
            HibpClient::new(&http),
        );
        Rig {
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
        }
    }

    fn onboard(&self, subkeys: KeyRingSubkeys, breached: HibpClient) -> Onb {
        build_onboarding(&self.fx, &self.sessions, subkeys, breached)
    }

    fn org(&self) -> OrgId {
        self.fx.org
    }

    fn team(&self) -> TeamId {
        self.fx.team
    }

    fn root(&self) -> &Actor {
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
    ) -> Result<InvitationLink, OnboardingError> {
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
    async fn member_invite(&self, email: &str) -> (InvitationLink, SecretValue) {
        let link = self
            .invite(self.root(), Some(self.team()), email, Role::Member)
            .await
            .unwrap();
        let token = query_of(&link.url, "invite");
        (link, token)
    }

    async fn onboarding_token(&self, link_token: &SecretValue) -> SecretValue {
        self.onboarding.get_token(link_token).await.unwrap().token
    }

    async fn claim(
        &self,
        token: &SecretValue,
        user: UserId,
    ) -> Result<IssuedSession, OnboardingError> {
        self.onboarding
            .claim(token.clone(), user, secret(PASSWORD), &here())
            .await
    }

    async fn settings(&self, change: impl FnOnce(&mut litellm_domain::identity::AuthSettings)) {
        let (mut settings, version) = self.identity.get_auth_settings().await.unwrap();
        change(&mut settings);
        self.identity
            .update_auth_settings(&audit(), version, &settings)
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

    async fn epoch(&self, user: UserId) -> i64 {
        sqlx::query_scalar!(
            "SELECT session_epoch FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn email_of(&self, user: UserId) -> String {
        sqlx::query_scalar!(
            "SELECT email FROM users WHERE id = $1",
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

    /// A pending invitation row written straight into the table, the way an attacker with a
    /// leaked invitation id would have it: for a user the app would never have invited.
    async fn forged_invitation(&self, user: UserId) -> InvitationId {
        let id = InvitationId::new(Ulid::new());
        let mut token = [0_u8; 32];
        OsRng.fill_bytes(&mut token);
        sqlx::query!(
            "INSERT INTO invitations (id, org_id, team_id, user_id, role, token_sha256, expires_at, created_by)
             VALUES ($1, $2, $3, $4, 'member', $5, now() + interval '1 day', 'test')",
            to_uuid(id.ulid()),
            to_uuid(self.org().ulid()),
            to_uuid(self.team().ulid()),
            to_uuid(user.ulid()),
            token.as_slice()
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
        id
    }

    /// A link of `user` to `provider` that is no provider-managed account.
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

    fn repo(&self) -> PgInvitationRepo {
        PgInvitationRepo::new(&self.fx.h.pools)
    }

    fn claim_of(&self, invitation: InvitationId, user: UserId) -> InvitationClaim {
        InvitationClaim {
            invitation,
            user,
            membership: MembershipId::new(Ulid::new()),
        }
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn invite_get_token_claim_end_to_end() {
    bounded(async {
        let rig = Rig::new("onb_e2e").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let link = rig
            .invite(&oa, Some(rig.team()), "Alice@Example.test", Role::Member)
            .await
            .unwrap();
        let invite = query_of(&link.url, "invite");
        let url = Url::parse(link.url.expose()).unwrap();
        assert_eq!(
            (url.host_str(), url.path()),
            (Some("gw.example.test"), "/ui/onboarding")
        );
        let user = link.user;
        assert_eq!(rig.email_of(user).await, "alice@example.test");
        assert_eq!(
            rig.password_hash(user).await,
            None,
            "an invitee has no password yet"
        );
        assert!(!rig.accepted(link.invitation).await);
        let stored = sqlx::query_scalar!(
            "SELECT token_sha256 FROM invitations WHERE id = $1",
            to_uuid(link.invitation.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            stored,
            hash_token(invite.expose()).0.to_vec(),
            "only the hash is stored"
        );
        assert!(
            !format!("{link:?}").contains(invite.expose()),
            "Debug hides the link token"
        );

        let old = rig.sessions.issue(user, None, &here()).await.unwrap();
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

        let session = rig.claim(&token.token, user).await.unwrap();
        assert!(rig.accepted(link.invitation).await);
        assert_eq!(
            rig.memberships(user).await,
            vec![("member".to_owned(), Some(rig.team().ulid()))]
        );
        assert_eq!(rig.epoch(user).await, 1);
        let phc = rig.password_hash(user).await.unwrap();
        assert!(phc.starts_with("$argon2id$") && !phc.contains(PASSWORD));

        assert_ne!(
            old.session_id, session.session_id,
            "a claim never reuses a session id"
        );
        assert_eq!(
            rig.sessions
                .authenticate(&old.session_id, None, None, false, &here())
                .await,
            Err(AuthError::Unauthenticated),
            "the session from before the claim is dead"
        );
        let live = rig.sessions.list(rig.root(), user).await.unwrap();
        assert!(
            live.len() == 1 && live[0].hash == session_hash(&session),
            "the claim deleted every earlier session"
        );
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
        let attempts = (0..8).map(|i| {
            let (onboarding, token) = (&rig.onboarding, token.clone());
            async move {
                onboarding
                    .claim(
                        token,
                        link.user,
                        secret(&format!("{PASSWORD}-{i}")),
                        &here(),
                    )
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
        assert_eq!(rig.memberships(link.user).await.len(), 1);
        assert_eq!(rig.epoch(link.user).await, 1, "the password changed once");
        assert_eq!(rig.audits("invitation.claim").await, 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn token_expires_after_fifteen_minutes() {
    bounded(async {
        let rig = Rig::new("onb_expiry").await;
        let (first, first_invite) = rig.member_invite("first@example.test").await;
        let (second, second_invite) = rig.member_invite("second@example.test").await;
        let first_token = rig.onboarding_token(&first_invite).await;
        let second_token = rig.onboarding_token(&second_invite).await;

        rig.advance(ONBOARDING_TOKEN_TTL - SignedDuration::from_secs(1));
        assert!(
            rig.claim(&first_token, first.user).await.is_ok(),
            "one second before the end"
        );
        rig.advance(SignedDuration::from_secs(2));
        assert_eq!(
            rig.claim(&second_token, second.user).await.unwrap_err(),
            OnboardingError::Expired,
            "one second after the end"
        );
        assert!(!rig.accepted(second.invitation).await);
        assert_eq!(rig.password_hash(second.user).await, None);

        let fresh = rig.onboarding_token(&second_invite).await;
        assert!(
            rig.claim(&fresh, second.user).await.is_ok(),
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
        let (first, first_invite) = rig.member_invite("before@example.test").await;
        let token = rig.onboarding_token(&first_invite).await;
        rig.onboarding.subkeys.follow(&kek_state(
            "kek-a",
            Some("kek-b"),
            RewrapPhase::WaitingForInstances,
        ));
        assert!(
            rig.claim(&token, first.user).await.is_ok(),
            "a token sealed before the rotation starts opens during the wait"
        );

        let (second, second_invite) = rig.member_invite("lagging@example.test").await;
        let activated = rig.onboard(
            subkeys(
                &rig.keys,
                &kek_state("kek-b", Some("kek-b"), RewrapPhase::Rewrapping),
            ),
            HibpClient::new(&rig.http),
        );
        let sealed_under_new = activated.get_token(&second_invite).await.unwrap().token;
        assert!(
            rig.claim(&sealed_under_new, second.user).await.is_ok(),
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
                rig.claim(candidate, link.user).await.unwrap_err(),
                OnboardingError::InvalidToken
            );
        }

        let forged = serde_json::json!({
            "invitation": link.invitation.to_string(),
            "user": link.user.to_string(),
            "expires_at_s": rig.fx.clock.now().as_second() + 600,
        });
        let unsigned = SecretValue::new(URL_SAFE_NO_PAD.encode(forged.to_string()));
        assert_eq!(
            rig.claim(&unsigned, link.user).await.unwrap_err(),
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
            rig.claim(&alien, link.user).await.unwrap_err(),
            OnboardingError::InvalidToken,
            "a token sealed by another deployment's KEK"
        );

        let stranger = UserId::new(Ulid::new());
        for wrong_user in [stranger, rig.fx.owner] {
            assert_eq!(
                rig.claim(&token, wrong_user).await.unwrap_err(),
                OnboardingError::InvalidToken,
                "unknown and existing users are answered alike"
            );
        }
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
            rig.password_hash(link.user).await,
            None,
            "nothing was claimed"
        );
        assert!(
            rig.claim(&token, link.user).await.is_ok(),
            "the genuine token still works"
        );
    })
    .await;
}

const PHC: &str = "$argon2id$v=19$m=19456,t=2,p=1$c29tZXNhbHRzb21lc2FsdA$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";

/// A pending invitation forged for `user` is refused by the repository and changes nothing.
async fn assert_unclaimable(rig: &Rig, user: UserId) {
    let invitation = rig.forged_invitation(user).await;
    let (password, memberships) = (rig.password_hash(user).await, rig.memberships(user).await);
    let outcome = rig
        .repo()
        .claim(
            &audit(),
            rig.fx.clock.now(),
            &rig.claim_of(invitation, user),
            PHC,
        )
        .await;
    assert_eq!(outcome, Err(ClaimError::NotClaimable));
    assert_eq!(rig.password_hash(user).await, password);
    assert_eq!(rig.memberships(user).await, memberships);
    assert!(!rig.accepted(invitation).await);
}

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
                    .claim(token, link.user, SecretValue::new(password), &here())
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
        assert_eq!(rig.password_hash(link.user).await, None);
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
                    .claim(token, link.user, SecretValue::new(password), &here())
                    .await
            }
        };
        assert_eq!(
            claim(BREACHED.to_owned()).await.unwrap_err(),
            OnboardingError::Breached
        );
        assert_eq!(
            rig.password_hash(link.user).await,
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
async fn existing_and_placeholder_addresses_cannot_be_invited() {
    bounded(async {
        let rig = Rig::new("onb_existing").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let before = (rig.count("users").await, rig.count("invitations").await);

        for email in ["dev@example.test", "OA@example.test"] {
            assert_eq!(
                rig.invite(&oa, Some(rig.team()), email, Role::Member)
                    .await
                    .unwrap_err(),
                OnboardingError::Conflict,
                "{email}"
            );
        }
        let hidden = rig
            .invite(&oa, Some(rig.team()), "root@example.test", Role::Member)
            .await;
        assert!(
            hidden.is_ok(),
            "an account outside the organization looks like a fresh address"
        );
        assert_eq!(
            (rig.count("users").await, rig.count("invitations").await),
            before
        );
        let platform_role = sqlx::query_scalar!(
            "SELECT platform_role FROM users WHERE email = 'root@example.test'"
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(platform_role.as_deref(), Some("platform_admin"));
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
        assert_eq!(
            (rig.count("users").await, rig.count("invitations").await),
            before,
            "refused invitations create nothing"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn reinvite_reuses_the_pending_user_and_counts_one_seat() {
    bounded(async {
        let rig = Rig::new("onb_reinvite").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let other_team = rig.fx.h.team(rig.org(), "other").await;
        let globex = rig.fx.h.org("globex").await;
        rig.directory.reload().await.unwrap();
        let (seats, users) = (rig.user_seats().await, rig.count("users").await);

        let first = rig
            .invite(&oa, Some(rig.team()), "twice@example.test", Role::Member)
            .await
            .unwrap();
        let second = rig
            .invite(&oa, Some(other_team), "Twice@Example.test", Role::Viewer)
            .await
            .unwrap();
        assert_eq!(first.user, second.user);
        assert_ne!(first.invitation, second.invitation);
        assert_eq!(rig.user_seats().await, seats + 1);
        assert_eq!(rig.count("users").await, users + 1);

        let other_org = InviteRequest {
            org: globex,
            team: None,
            email: "twice@example.test".to_owned(),
            role: Role::OrgAdmin,
        };
        assert_eq!(
            rig.onboarding
                .invite(rig.root(), other_org)
                .await
                .unwrap_err(),
            OnboardingError::Conflict,
            "a pending invitee of one organization is not invitable into another"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn second_invitation_cannot_reset_a_claimed_password() {
    bounded(async {
        let rig = Rig::new("onb_second").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let other_team = rig.fx.h.team(rig.org(), "other").await;
        let first = rig
            .invite(&oa, Some(rig.team()), "dual@example.test", Role::Member)
            .await
            .unwrap();
        let second = rig
            .invite(&oa, Some(other_team), "dual@example.test", Role::Member)
            .await
            .unwrap();
        let first_token = rig.onboarding_token(&query_of(&first.url, "invite")).await;
        let second_token = rig.onboarding_token(&query_of(&second.url, "invite")).await;

        assert!(rig.claim(&first_token, first.user).await.is_ok());
        let claimed = rig.password_hash(first.user).await;
        assert_eq!(
            rig.onboarding
                .claim(
                    second_token,
                    second.user,
                    secret("another-password-0123456789"),
                    &here()
                )
                .await
                .unwrap_err(),
            OnboardingError::InvalidToken,
            "the account has its password; a second link cannot change it"
        );
        assert_eq!(rig.password_hash(first.user).await, claimed);
        assert!(!rig.accepted(second.invitation).await);
        assert_eq!(rig.epoch(first.user).await, 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_an_account_that_has_a_password() {
    bounded(async {
        let rig = Rig::new("onb_has_password").await;
        let victim = rig.fx.owner;
        rig.logins
            .set_password(&audit(), victim, "$argon2id$existing")
            .await
            .unwrap();
        assert_unclaimable(&rig, victim).await;
        assert_eq!(
            rig.password_hash(victim).await.as_deref(),
            Some("$argon2id$existing")
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_an_account_with_an_identity_link() {
    bounded(async {
        let rig = Rig::new("onb_linked").await;
        let provider = rig.provider(ProviderMode::Active).await;
        let linked = rig.fx.h.user("linked@example.test", None).await;
        rig.link(linked, provider).await;
        assert_unclaimable(&rig, linked).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_a_provider_managed_account() {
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
        assert_unclaimable(&rig, managed).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_a_platform_administrator() {
    bounded(async {
        let rig = Rig::new("onb_platform").await;
        let admin = rig
            .fx
            .h
            .user("admin2@example.test", Some(Role::PlatformAdmin))
            .await;
        assert_unclaimable(&rig, admin).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_an_inactive_account() {
    bounded(async {
        let rig = Rig::new("onb_inactive").await;
        let parked = rig.fx.h.user("parked@example.test", None).await;
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(parked.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_unclaimable(&rig, parked).await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_refuses_another_users_invitation() {
    bounded(async {
        let rig = Rig::new("onb_other_user").await;
        let other = rig.fx.h.user("other@example.test", None).await;
        let invitation = rig.forged_invitation(other).await;
        let pending = rig.fx.h.user("pending@example.test", None).await;
        assert_eq!(
            rig.repo()
                .claim(
                    &audit(),
                    rig.fx.clock.now(),
                    &rig.claim_of(invitation, pending),
                    PHC
                )
                .await,
            Err(ClaimError::NotClaimable)
        );
        assert_eq!(rig.password_hash(pending).await, None);
        assert!(!rig.accepted(invitation).await);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn repository_refuses_an_invitation_onto_a_just_in_time_user() {
    bounded(async {
        let rig = Rig::new("onb_jit_create").await;
        let provider = rig.provider(ProviderMode::Active).await;
        let jit = UserId::new(Ulid::new());
        let placeholder = format!("{}@jit.invalid", jit.ulid().to_string().to_lowercase());
        sqlx::query!(
            "INSERT INTO users (id, email, home_org_id, managed_by_provider_id) VALUES ($1, $2, $3, $4)",
            to_uuid(jit.ulid()),
            placeholder,
            to_uuid(rig.org().ulid()),
            to_uuid(provider.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        rig.link(jit, provider).await;
        assert_unclaimable(&rig, jit).await;

        let new = NewInvitation {
            id: InvitationId::new(Ulid::new()),
            user: UserId::new(Ulid::new()),
            org: rig.org(),
            team: Some(rig.team()),
            email: placeholder,
            role: Role::Member,
            token_sha256: [7; 32],
            expires_at: rig.fx.clock.now().checked_add(INVITATION_TTL).unwrap(),
        };
        let limit = LimitContext {
            point: litellm_domain::license::limits::LimitPoint::InviteUser,
            limits: None,
            auto_router_entitled: false,
            audit_id: EventId::new(Ulid::new()),
            alert_id: EventId::new(Ulid::new()),
        };
        assert!(
            rig.repo().create(&audit(), &new, &limit).await.is_err(),
            "the repository refuses it even without the app's checks"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_grants_no_verified_identity_or_domain() {
    bounded(async {
        let rig = Rig::new("onb_no_identity").await;
        let (link, invite) = rig.member_invite("plain@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        rig.claim(&token, link.user).await.unwrap();

        assert_eq!(rig.count("identities").await, 0, "a password claim links no identity");
        assert_eq!(rig.count("domains").await, 0, "an invitation verifies no domain");
        let row = sqlx::query!(
            "SELECT platform_role, managed_by_provider_id, home_org_id, status FROM users WHERE id = $1",
            to_uuid(link.user.ulid())
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            (row.platform_role, row.managed_by_provider_id, row.home_org_id, row.status.as_str()),
            (None, None, Some(to_uuid(rig.org().ulid())), "active")
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn replayed_token_and_link_are_refused_after_the_claim() {
    bounded(async {
        let rig = Rig::new("onb_replay").await;
        let (done, invite) = rig.member_invite("done@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        rig.claim(&token, done.user).await.unwrap();
        let claimed = rig.password_hash(done.user).await;

        assert_eq!(
            rig.claim(&token, done.user).await.unwrap_err(),
            OnboardingError::AlreadyAccepted
        );
        assert_eq!(
            rig.onboarding.get_token(&invite).await.unwrap_err(),
            OnboardingError::AlreadyAccepted
        );
        assert_eq!(rig.password_hash(done.user).await, claimed);
        assert_eq!(rig.epoch(done.user).await, 1);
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
            rig.claim(&token, gone.user).await.unwrap_err(),
            OnboardingError::Revoked
        );
        assert_eq!(rig.password_hash(gone.user).await, None);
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
async fn soon_expiring(rig: &Rig) -> (InvitationLink, SecretValue, SecretValue) {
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
        let (late, _, token) = soon_expiring(&rig).await;
        assert_eq!(
            rig.claim(&token, late.user).await.unwrap_err(),
            OnboardingError::Expired,
            "the onboarding token is alive but the invitation is not"
        );
        assert_eq!(rig.password_hash(late.user).await, None);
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
        let link = rig
            .invite(&oa, Some(rig.team()), "sso@example.test", Role::Member)
            .await
            .unwrap();
        let url = Url::parse(link.url.expose()).unwrap();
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
        let (before, invite) = rig.member_invite("before@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        rig.policy(true).await;
        assert_eq!(
            rig.claim(&token, before.user).await.unwrap_err(),
            OnboardingError::PolicyRequiresSso
        );
        assert_eq!(rig.password_hash(before.user).await, None);

        rig.policy(false).await;
        assert!(
            rig.claim(&token, before.user).await.is_ok(),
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
        let refused = rig.claim(&secret("x"), link.user).await;
        let session = rig.claim(&token.token, link.user).await.unwrap();
        let phc = rig.password_hash(link.user).await.unwrap();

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
        let session = rig.claim(&token.token, link.user).await.unwrap();
        let phc = rig.password_hash(link.user).await.unwrap();

        let stored = rig.recorded_text().await;
        assert!(stored.contains("invitation.claim") || stored.contains(&link.user.to_string()));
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

fn new_invitation(rig: &Rig, email: &str) -> NewInvitation {
    NewInvitation {
        id: InvitationId::new(Ulid::new()),
        user: UserId::new(Ulid::new()),
        org: rig.org(),
        team: Some(rig.team()),
        email: email.to_owned(),
        role: Role::Member,
        token_sha256: rand_hash(),
        expires_at: rig.fx.clock.now().checked_add(INVITATION_TTL).unwrap(),
    }
}

fn rand_hash() -> [u8; 32] {
    let mut hash = [0_u8; 32];
    OsRng.fill_bytes(&mut hash);
    hash
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_full_hard_user_limit_refuses_the_invitation_with_a_typed_error() {
    bounded(async {
        let rig = Rig::new("onb_limit").await;
        let seats = rig.user_seats().await;
        let (users, invitations) = (rig.count("users").await, rig.count("invitations").await);
        let outcome = rig
            .repo()
            .create(
                &audit(),
                &new_invitation(&rig, "full@example.test"),
                &hard_limit(seats),
            )
            .await;
        assert!(
            matches!(outcome, Err(IdentityRepoError::LicenseLimit(_))),
            "{outcome:?}"
        );
        assert_eq!(
            (
                rig.count("users").await,
                rig.count("invitations").await,
                rig.user_seats().await
            ),
            (users, invitations, seats)
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrent_invitations_never_cross_the_user_limit() {
    bounded(async {
        let rig = Rig::new("onb_limit_race").await;
        let seats = rig.user_seats().await;
        let users = rig.count("users").await;
        let attempts = (0..5).map(|i| {
            let (repo, new) = (
                rig.repo(),
                new_invitation(&rig, &format!("race{i}@example.test")),
            );
            async move { repo.create(&audit(), &new, &hard_limit(seats + 1)).await }
        });
        let results = join_all(attempts).await;
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
        assert!(
            results
                .iter()
                .filter(|r| r.is_err())
                .all(|r| matches!(r, Err(IdentityRepoError::LicenseLimit(_))))
        );
        assert_eq!(rig.count("users").await, users + 1);
        assert_eq!(rig.user_seats().await, seats + 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn foreign_account_addresses_look_like_fresh_ones_to_org_admins() {
    bounded(async {
        let rig = Rig::new("onb_no_enumeration").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let globex = rig.fx.h.org("globex").await;
        let bob = rig.fx.h.user("bob@globex.test", None).await;
        let globex_team = rig.fx.h.team(globex, "ops").await;
        rig.fx
            .h
            .member(bob, globex, Some(globex_team), Role::Member)
            .await;
        let before = (rig.count("users").await, rig.count("invitations").await);

        let foreign = rig
            .invite(&oa, Some(rig.team()), "bob@globex.test", Role::Member)
            .await;
        let fresh = rig
            .invite(&oa, Some(rig.team()), "nobody@globex.test", Role::Member)
            .await;
        let (foreign, fresh) = (foreign.unwrap(), fresh.unwrap());
        let shape = |link: &InvitationLink| {
            let url = Url::parse(link.url.expose()).unwrap();
            (
                url.path().to_owned(),
                url.query_pairs()
                    .map(|(k, v)| (k.into_owned(), v.len()))
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(shape(&foreign), shape(&fresh));
        assert_eq!(
            (rig.count("users").await, rig.count("invitations").await),
            (before.0 + 1, before.1 + 1),
            "only the fresh address created anything"
        );
        assert_eq!(rig.password_hash(bob).await, None);

        let request = InviteRequest {
            org: rig.org(),
            team: Some(rig.team()),
            email: "bob@globex.test".to_owned(),
            role: Role::Member,
        };
        assert_eq!(
            rig.onboarding
                .invite(rig.root(), request)
                .await
                .unwrap_err(),
            OnboardingError::Conflict,
            "a platform administrator keeps seeing the conflict"
        );
        assert_eq!(
            rig.invite(&oa, Some(rig.team()), "dev@example.test", Role::Member)
                .await
                .unwrap_err(),
            OnboardingError::Conflict,
            "an account of the own organization keeps the conflict"
        );
    })
    .await;
}

async fn live(rig: &Rig, user: UserId) -> bool {
    sqlx::query_scalar!(
        r#"SELECT deleted_at IS NULL AS "live!" FROM users WHERE id = $1"#,
        to_uuid(user.ulid())
    )
    .fetch_one(&rig.fx.h.pool)
    .await
    .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revoking_an_untouched_invitation_removes_the_invitee_and_frees_the_seat() {
    bounded(async {
        let rig = Rig::new("onb_revoke_frees").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let globex = rig.fx.h.org("globex").await;
        rig.directory.reload().await.unwrap();
        let seats = rig.user_seats().await;
        let link = rig
            .invite(&oa, Some(rig.team()), "gone@example.test", Role::Member)
            .await
            .unwrap();
        assert_eq!(rig.user_seats().await, seats + 1);
        rig.onboarding.revoke(&oa, link.invitation).await.unwrap();
        assert!(!live(&rig, link.user).await);
        assert_eq!(rig.user_seats().await, seats);

        let elsewhere = InviteRequest {
            org: globex,
            team: None,
            email: "gone@example.test".to_owned(),
            role: Role::OrgAdmin,
        };
        assert!(
            rig.onboarding.invite(rig.root(), elsewhere).await.is_ok(),
            "the address is free again"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revoking_keeps_an_invitee_that_has_another_pending_invitation() {
    bounded(async {
        let rig = Rig::new("onb_revoke_other_pending").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let other_team = rig.fx.h.team(rig.org(), "other").await;
        let seats = rig.user_seats().await;
        let first = rig
            .invite(&oa, Some(rig.team()), "kept@example.test", Role::Member)
            .await
            .unwrap();
        rig.invite(&oa, Some(other_team), "kept@example.test", Role::Member)
            .await
            .unwrap();
        rig.onboarding.revoke(&oa, first.invitation).await.unwrap();
        assert!(live(&rig, first.user).await);
        assert_eq!(rig.user_seats().await, seats + 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revoking_keeps_an_invitee_that_has_a_membership() {
    bounded(async {
        let rig = Rig::new("onb_revoke_member").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let other_team = rig.fx.h.team(rig.org(), "other").await;
        let seats = rig.user_seats().await;
        let link = rig
            .invite(&oa, Some(rig.team()), "kept@example.test", Role::Member)
            .await
            .unwrap();
        rig.fx
            .h
            .member(link.user, rig.org(), Some(other_team), Role::Viewer)
            .await;
        rig.onboarding.revoke(&oa, link.invitation).await.unwrap();
        assert!(live(&rig, link.user).await);
        assert_eq!(rig.user_seats().await, seats + 1);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revoking_keeps_an_invitee_that_has_a_password() {
    bounded(async {
        let rig = Rig::new("onb_revoke_password").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let link = rig
            .invite(&oa, Some(rig.team()), "kept@example.test", Role::Member)
            .await
            .unwrap();
        rig.logins
            .set_password(&audit(), link.user, "$argon2id$set-elsewhere")
            .await
            .unwrap();
        rig.onboarding.revoke(&oa, link.invitation).await.unwrap();
        assert!(live(&rig, link.user).await);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_is_refused_when_the_organization_was_deleted_after_the_invitation() {
    bounded(async {
        let rig = Rig::new("onb_org_deleted").await;
        let (link, invite) = rig.member_invite("late@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        sqlx::query!(
            "UPDATE organizations SET deleted_at = now() WHERE id = $1",
            to_uuid(rig.org().ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            rig.claim(&token, link.user).await.unwrap_err(),
            OnboardingError::InvalidToken
        );
        assert_eq!(rig.password_hash(link.user).await, None);
        assert!(rig.memberships(link.user).await.is_empty());
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_is_refused_when_the_team_was_deleted_after_the_invitation() {
    bounded(async {
        let rig = Rig::new("onb_team_deleted").await;
        let (link, invite) = rig.member_invite("late@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        sqlx::query!(
            "UPDATE teams SET deleted_at = now() WHERE id = $1",
            to_uuid(rig.team().ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            rig.claim(&token, link.user).await.unwrap_err(),
            OnboardingError::InvalidToken
        );
        assert_eq!(rig.password_hash(link.user).await, None);
        assert!(rig.memberships(link.user).await.is_empty());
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
            "user": link.user.to_string(),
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
            rig.claim(&sealed_for(SubkeyPurpose::UiPluginToken), link.user)
                .await
                .unwrap_err(),
            OnboardingError::InvalidToken,
            "a token sealed with another purpose's subkey"
        );
        assert!(
            rig.claim(&sealed_for(SubkeyPurpose::Onboarding), link.user)
                .await
                .is_ok(),
            "the same construction with the onboarding subkey opens"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claimed_account_is_no_verified_owner_of_its_address_for_domain_jit() {
    bounded(async {
        let rig = Rig::new("onb_no_domain_owner").await;
        let provider = rig.provider(ProviderMode::Active).await;
        let (link, invite) = rig.member_invite("plain@example.test").await;
        let token = rig.onboarding_token(&invite).await;
        rig.claim(&token, link.user).await.unwrap();

        let lookup = rig
            .logins
            .login_facts(provider, "fresh-subject", Some("plain@example.test"))
            .await
            .unwrap();
        assert_eq!(lookup.linked, None, "no identity is linked by the address");
        assert_eq!(
            lookup.invitation, None,
            "the consumed invitation matches nothing"
        );
        assert_eq!(lookup.invitation_id, None);
        assert_eq!(
            lookup.verified_domain_org, None,
            "the address's domain is verified by no organization"
        );
        assert!(!lookup.user_is_platform_admin);
        assert_eq!(rig.count("identities").await, 0);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revoke_racing_a_new_invitation_never_deletes_the_reinvited_user() {
    bounded(async {
        let rig = Rig::new("onb_revoke_race").await;
        let oa = rig.org_admin("oa@example.test", rig.org()).await;
        let link = rig
            .invite(&oa, Some(rig.team()), "race@example.test", Role::Member)
            .await
            .unwrap();
        let mut holder = rig.fx.h.pool.begin().await.unwrap();
        sqlx::query_scalar!(
            "SELECT id FROM users WHERE id = $1 FOR UPDATE",
            to_uuid(link.user.ulid())
        )
        .fetch_one(&mut *holder)
        .await
        .unwrap();
        let revoke = rig.onboarding.revoke(&oa, link.invitation);
        let reinvite = async {
            tokio::time::sleep(std::time::Duration::from_millis(400)).await;
            let mut token = [0_u8; 32];
            OsRng.fill_bytes(&mut token);
            sqlx::query!(
                "INSERT INTO invitations (id, org_id, team_id, user_id, role, token_sha256, expires_at, created_by)
                 VALUES ($1, $2, $3, $4, 'member', $5, now() + interval '1 day', 'test')",
                to_uuid(Ulid::new()),
                to_uuid(rig.org().ulid()),
                to_uuid(rig.team().ulid()),
                to_uuid(link.user.ulid()),
                token.as_slice()
            )
            .execute(&mut *holder)
            .await
            .unwrap();
            holder.commit().await.unwrap();
        };
        let (revoked, ()) = tokio::join!(revoke, reinvite);
        revoked.unwrap();
        assert!(
            live(&rig, link.user).await,
            "the user holding a pending invitation survives the revoke of another"
        );
    })
    .await;
}
