//! Local accounts, server sessions, CSRF, logout, password change and the bootstrap password
//! (plan Task 18; design §8.1, §8.21.10; D11–D14, D30, D40) over PostgreSQL and Redis.

use std::net::IpAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use jiff::SignedDuration;
use litellm_app::UlidGen;
use litellm_app::auth::{AuthConfig, AuthError, RequestContext};
use litellm_app::identity::directory::IdentityDirectory;
use litellm_app::identity::local::{LocalLogin, LoginError, LoginResult};
use litellm_app::identity::sessions::{IssuedSession, SessionError, Sessions};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope};
use litellm_domain::identity::AuthSettings;
use litellm_domain::identity::login::OrgAuthPolicy;
use litellm_domain::identity::password::{PasswordPolicy, PasswordRejection};
use litellm_domain::ids::{EventId, OrgId, UserId};
use litellm_domain::keys::hash_token;
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_identity::{Argon2Hasher, HibpClient};
use litellm_infra_postgres::identity::PgIdentityRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::logins::PgLoginRepo;
use litellm_infra_redis::{KeySpace, RedisFlowStore, RedisLoginThrottle, RedisSessionStore};
use litellm_ports::identity::{IdentityRepo, LoginRepo, PasswordHasher};
use litellm_ports::sessions::{SessionHash, SessionRecord, SessionStore, SessionStoreError};
use litellm_ports::tenancy::{Actor, AuditActorKind, AuditEntry};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::spans::{SpanCapture, set_thread_default};
use litellm_util::secret::SecretValue;
use tracing_subscriber::fmt::format::FmtSpan;
use ulid::Ulid;

use super::faults::{FlakyLogin, LoginSwitches};
use crate::app::auth::start;
use crate::app::keys::{Fx, TestClock, fixture};
use crate::infra_redis::limiter::connect;
use crate::support::{LogBuf, bounded};

const PASSWORD: &str = "correct horse battery staple";
const WRONG: &str = "wrong-password-0123456789";
const MASTER: &str = "bootstrap-master-key-for-tests-0001";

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

fn ctx(client: [u8; 4]) -> RequestContext {
    RequestContext {
        peer: IpAddr::from([10, 0, 0, 2]),
        client_ip: IpAddr::from(client),
        route: "/auth/v1/local/login".to_owned(),
        trusted_peer: false,
        identity_headers: std::collections::BTreeMap::new(),
        method: "POST".to_owned(),
        webhook_headers: std::collections::BTreeMap::new(),
    }
}

fn here() -> RequestContext {
    ctx([203, 0, 113, 9])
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

fn session_hash(issued: &IssuedSession) -> SessionHash {
    SessionHash(hash_token(issued.session_id.expose()).0)
}

fn issued(result: Result<LoginResult, LoginError>) -> IssuedSession {
    match result {
        Ok(LoginResult::Session(session)) => session,
        other => panic!("expected a session, got {other:?}"),
    }
}

struct Rig {
    fx: Fx,
    redis: TestRedis,
    identity: PgIdentityRepo,
    logins: PgLoginRepo,
    directory: IdentityDirectory<PgIdentityRepo>,
    http: HttpClients,
    hasher: Argon2Hasher,
    sessions: Arc<Sess>,
    login: Login,
}

async fn assemble(
    redis: &TestRedis,
    clock: &TestClock,
    logins: &PgLoginRepo,
    directory: &IdentityDirectory<PgIdentityRepo>,
    http: &HttpClients,
) -> (Arc<Sess>, Login) {
    let client = connect(redis).await;
    let keys = || KeySpace::new(redis.prefix());
    let sessions = Arc::new(Sessions::new(
        Arc::new(logins.clone()),
        RedisSessionStore::new(client.clone(), keys()),
        directory.clone(),
        clock.clone(),
    ));
    let login = LocalLogin::new(
        Argon2Hasher::new(),
        HibpClient::new(http),
        RedisLoginThrottle::new(client.clone(), keys()),
        RedisFlowStore::new(client, keys()),
        Arc::clone(&sessions),
        UlidGen,
    );
    (sessions, login)
}

impl Rig {
    async fn new(case: &str) -> Rig {
        let fx = fixture(case).await;
        let redis = TestRedis::new(case).unwrap();
        let identity = PgIdentityRepo::new(&fx.h.pools);
        let logins = PgLoginRepo::new(&fx.h.pools);
        let directory = IdentityDirectory::load(identity.clone()).await.unwrap();
        let http = HttpClients::new(HttpConfig::default()).unwrap();
        let (sessions, login) = assemble(&redis, &fx.clock, &logins, &directory, &http).await;
        Rig {
            fx,
            redis,
            identity,
            logins,
            directory,
            http,
            hasher: Argon2Hasher::new(),
            sessions,
            login,
        }
    }

    /// New application objects over the same databases, as after a process restart.
    async fn restart(&mut self) {
        let (sessions, login) = assemble(
            &self.redis,
            &self.fx.clock,
            &self.logins,
            &self.directory,
            &self.http,
        )
        .await;
        self.sessions = sessions;
        self.login = login;
    }

    async fn set_password(&self, user: UserId, password: &str) {
        let phc = self.hasher.hash(&secret(password)).await.unwrap();
        self.logins
            .set_password(&audit(), user, &phc)
            .await
            .unwrap();
    }

    async fn user(&self, email: &str, role: Option<Role>, password: &str) -> UserId {
        let user = self.fx.h.user(email, role).await;
        self.set_password(user, password).await;
        user
    }

    async fn home_org(&self, user: UserId, org: OrgId) {
        sqlx::query!(
            "UPDATE users SET home_org_id = $2 WHERE id = $1",
            to_uuid(user.ulid()),
            to_uuid(org.ulid())
        )
        .execute(&self.fx.h.pool)
        .await
        .unwrap();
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

    async fn stored_hash(&self, user: UserId) -> Option<String> {
        sqlx::query_scalar!(
            "SELECT password_hash FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&self.fx.h.pool)
        .await
        .unwrap()
    }

    async fn attempt(
        &self,
        email: &str,
        password: &str,
        ctx: &RequestContext,
    ) -> Result<LoginResult, LoginError> {
        self.login.login(email, secret(password), ctx, false).await
    }

    async fn session(&self, email: &str, password: &str) -> IssuedSession {
        issued(self.attempt(email, password, &here()).await)
    }

    async fn authenticate(&self, s: &IssuedSession) -> Result<Actor, AuthError> {
        self.sessions
            .authenticate(&s.session_id, None, None, false, &here())
            .await
    }

    async fn post_with(
        &self,
        s: &IssuedSession,
        header: Option<&SecretValue>,
        cookie: Option<&SecretValue>,
    ) -> Result<Actor, AuthError> {
        self.sessions
            .authenticate(&s.session_id, header, cookie, true, &here())
            .await
    }

    async fn post(&self, s: &IssuedSession) -> Result<Actor, AuthError> {
        self.sessions
            .authenticate(&s.session_id, Some(&s.csrf), Some(&s.csrf), true, &here())
            .await
    }

    async fn settings(&self, change: impl FnOnce(&mut AuthSettings)) {
        let (mut settings, version) = self.identity.get_auth_settings().await.unwrap();
        change(&mut settings);
        self.identity
            .update_auth_settings(&audit(), version, &settings, false)
            .await
            .unwrap();
        self.directory.reload().await.unwrap();
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn login_issues_session_and_csrf() {
    bounded(async {
        let rig = Rig::new("local_session_csrf").await;
        let user = rig.user("alice@example.test", None, PASSWORD).await;
        let s = rig.session("alice@example.test", PASSWORD).await;
        assert!(s.session_id.expose().len() >= 43, "at least 256 bits");
        assert!(s.csrf.expose().len() >= 43, "at least 256 bits");

        let actor = rig.authenticate(&s).await.unwrap();
        assert_eq!(actor.subject.caller, Caller::Session { user });
        assert_eq!(actor.audit_id, user.to_string());
        let other = secret("not-the-token-0123456789012345678901234");
        assert_eq!(
            rig.post_with(&s, None, None).await,
            Err(AuthError::CsrfFailed)
        );
        assert_eq!(
            rig.post_with(&s, Some(&s.csrf), None).await,
            Err(AuthError::CsrfFailed)
        );
        assert_eq!(
            rig.post_with(&s, None, Some(&s.csrf)).await,
            Err(AuthError::CsrfFailed)
        );
        assert_eq!(
            rig.post_with(&s, Some(&s.csrf), Some(&other)).await,
            Err(AuthError::CsrfFailed),
            "a header that differs from the cookie"
        );
        assert_eq!(
            rig.post_with(&s, Some(&other), Some(&other)).await,
            Err(AuthError::CsrfFailed),
            "header and cookie agree but are not the session's token"
        );
        assert_eq!(
            rig.post_with(&s, Some(&s.session_id), Some(&s.session_id))
                .await,
            Err(AuthError::CsrfFailed),
            "the session id is not the CSRF token"
        );
        assert!(
            rig.post_with(&s, Some(&s.csrf), Some(&s.csrf))
                .await
                .is_ok()
        );

        let again = rig.session("alice@example.test", PASSWORD).await;
        assert_ne!(s.session_id, again.session_id, "a login never reuses an id");
        assert_ne!(s.csrf, again.csrf);
        assert!(
            rig.authenticate(&s).await.is_ok(),
            "a second login keeps the first session"
        );

        let junk = secret("short");
        assert_eq!(
            rig.sessions
                .authenticate(&junk, None, None, false, &here())
                .await,
            Err(AuthError::Unauthenticated)
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unknown_user_and_wrong_password_are_indistinguishable() {
    bounded(async {
        let capture = SpanCapture::install();
        let rig = Rig::new("local_indistinguishable").await;
        rig.user("bob@example.test", None, PASSWORD).await;
        let no_password = rig.fx.h.user("sso-only@example.test", None).await;
        let verifications = || capture.closed("password.verify").len();
        let base = verifications();

        let wrong = rig.attempt("bob@example.test", WRONG, &here()).await;
        assert_eq!(verifications(), base + 1);
        let unknown = rig.attempt("nobody@example.test", WRONG, &here()).await;
        assert_eq!(
            verifications(),
            base + 2,
            "an unknown account is still hashed"
        );
        let without_password = rig.attempt("sso-only@example.test", WRONG, &here()).await;
        assert_eq!(
            verifications(),
            base + 3,
            "so is an account without a password"
        );

        assert_eq!(wrong, Err(LoginError::InvalidCredentials));
        assert_eq!(unknown, wrong);
        assert_eq!(without_password, wrong);
        assert_eq!(rig.stored_hash(no_password).await, None);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn throttle_bans_after_ten_and_survives_restart_of_app_objects() {
    bounded(async {
        let mut rig = Rig::new("local_throttle_ban").await;
        rig.user("carol@example.test", None, PASSWORD).await;
        let attacker = ctx([203, 0, 113, 50]);
        for n in 1..=9 {
            assert_eq!(
                rig.attempt(&format!("ghost{n}@example.test"), WRONG, &attacker)
                    .await,
                Err(LoginError::InvalidCredentials),
                "failure {n}"
            );
        }
        let tenth = rig.attempt("ghost10@example.test", WRONG, &attacker).await;
        assert!(
            matches!(tenth, Err(LoginError::Throttled { retry_after })
                if retry_after > Duration::ZERO && retry_after <= Duration::from_secs(300)),
            "{tenth:?}"
        );
        assert!(
            matches!(
                rig.attempt("carol@example.test", PASSWORD, &attacker).await,
                Err(LoginError::Throttled { .. })
            ),
            "the right password does not lift a ban"
        );

        rig.restart().await;
        assert!(
            matches!(
                rig.attempt("carol@example.test", PASSWORD, &attacker).await,
                Err(LoginError::Throttled { .. })
            ),
            "the ban lives in Redis, not in the application objects"
        );

        let neighbour = ctx([203, 0, 113, 51]);
        assert!(
            rig.attempt("carol@example.test", PASSWORD, &neighbour)
                .await
                .is_ok()
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn failed_logins_wait_for_the_throttle_delay_and_successes_do_not() {
    bounded(async {
        let rig = Rig::new("local_throttle_delay").await;
        rig.user("dave@example.test", None, PASSWORD).await;
        let mut took = Vec::new();
        for _ in 0..4 {
            let started = Instant::now();
            assert_eq!(
                rig.attempt("dave@example.test", WRONG, &here()).await,
                Err(LoginError::InvalidCredentials)
            );
            took.push(started.elapsed());
        }
        assert!(
            took[2] >= Duration::from_secs(1),
            "third failure waits 1 s: {took:?}"
        );
        assert!(
            took[3] >= Duration::from_secs(2),
            "fourth failure waits 2 s: {took:?}"
        );

        let started = Instant::now();
        assert!(
            rig.attempt("dave@example.test", PASSWORD, &here())
                .await
                .is_ok()
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "a successful login is not slowed down by earlier failures"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sso_enforced_org_blocks_password_but_not_platform_admin() {
    bounded(async {
        let rig = Rig::new("local_sso_enforced").await;
        let org = rig.fx.org;
        let member = rig.user("erin@example.test", None, PASSWORD).await;
        let admin = rig
            .user("root-two@example.test", Some(Role::PlatformAdmin), PASSWORD)
            .await;
        rig.home_org(member, org).await;
        rig.home_org(admin, org).await;
        assert!(
            rig.attempt("erin@example.test", PASSWORD, &here())
                .await
                .is_ok()
        );

        let policy = OrgAuthPolicy {
            sso_enforced: true,
            allowed_providers: Vec::new(),
        };
        rig.identity
            .put_auth_policy(&audit(), org, &policy)
            .await
            .unwrap();
        rig.directory.reload().await.unwrap();

        assert_eq!(
            rig.attempt("erin@example.test", PASSWORD, &here()).await,
            Err(LoginError::PolicyRequiresSso)
        );
        assert_eq!(
            rig.attempt("erin@example.test", WRONG, &here()).await,
            Err(LoginError::InvalidCredentials),
            "the policy is not disclosed before the password matched"
        );
        assert!(
            rig.attempt("root-two@example.test", PASSWORD, &here())
                .await
                .is_ok()
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn session_epoch_bump_invalidates_existing_sessions() {
    bounded(async {
        let rig = Rig::new("local_epoch").await;
        let user = rig.user("frank@example.test", None, PASSWORD).await;
        let s = rig.session("frank@example.test", PASSWORD).await;
        assert!(rig.post(&s).await.is_ok());

        rig.fx
            .h
            .tenancy
            .disable_user(&rig.fx.h.root, user)
            .await
            .unwrap();

        assert_eq!(rig.authenticate(&s).await, Err(AuthError::Unauthenticated));
        assert_eq!(rig.post(&s).await, Err(AuthError::Unauthenticated));
        assert_eq!(
            rig.attempt("frank@example.test", PASSWORD, &here()).await,
            Err(LoginError::Disabled)
        );
        assert_eq!(
            rig.attempt("frank@example.test", WRONG, &here()).await,
            Err(LoginError::InvalidCredentials),
            "a disabled account is not disclosed without the password"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn password_change_kills_other_sessions_and_reissues_current() {
    bounded(async {
        let rig = Rig::new("local_password_change").await;
        let user = rig.user("grace@example.test", None, PASSWORD).await;
        let first = rig.session("grace@example.test", PASSWORD).await;
        let second = rig.session("grace@example.test", PASSWORD).await;
        let actor = rig.post(&first).await.unwrap();
        let new_password = "a brand new passphrase";
        let epoch = rig.epoch(user).await;

        assert_eq!(
            rig.login
                .change_password(&actor, secret(WRONG), secret(new_password), &here())
                .await,
            Err(LoginError::InvalidCredentials)
        );
        assert_eq!(
            rig.login
                .change_password(&actor, secret(PASSWORD), secret("short"), &here())
                .await,
            Err(LoginError::PasswordRejected(PasswordRejection::TooShort {
                min: 12
            }))
        );
        assert_eq!(
            rig.epoch(user).await,
            epoch,
            "rejected changes touch nothing"
        );
        assert!(rig.authenticate(&first).await.is_ok());

        let reissued = rig
            .login
            .change_password(&actor, secret(PASSWORD), secret(new_password), &here())
            .await
            .unwrap();

        assert_eq!(rig.epoch(user).await, epoch + 1);
        assert_eq!(
            rig.authenticate(&first).await,
            Err(AuthError::Unauthenticated)
        );
        assert_eq!(
            rig.authenticate(&second).await,
            Err(AuthError::Unauthenticated)
        );
        assert_ne!(reissued.session_id, first.session_id);
        let fresh = rig.post(&reissued).await.unwrap();
        assert_eq!(fresh.subject.caller, Caller::Session { user });
        assert_eq!(
            rig.attempt("grace@example.test", PASSWORD, &here()).await,
            Err(LoginError::InvalidCredentials)
        );
        assert!(
            rig.attempt("grace@example.test", new_password, &here())
                .await
                .is_ok()
        );
        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'user.password_change'"#
        )
        .fetch_one(&rig.fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            audited, 2,
            "the setup password and the change are both audited"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn idle_and_absolute_timeouts() {
    bounded(async {
        let rig = Rig::new("local_timeouts").await;
        rig.user("heidi@example.test", None, PASSWORD).await;
        let hours = |n: i64| SignedDuration::from_hours(n);

        let idle = rig.session("heidi@example.test", PASSWORD).await;
        rig.fx
            .clock
            .advance(hours(8) + SignedDuration::from_secs(1));
        assert_eq!(
            rig.authenticate(&idle).await,
            Err(AuthError::Unauthenticated),
            "8 h without a request"
        );

        let active = rig.session("heidi@example.test", PASSWORD).await;
        for elapsed in [7, 14, 21] {
            rig.fx.clock.advance(hours(7));
            assert!(
                rig.authenticate(&active).await.is_ok(),
                "{elapsed} h in, requests keep the session idle-alive"
            );
        }
        rig.fx.clock.advance(hours(7));
        assert_eq!(
            rig.authenticate(&active).await,
            Err(AuthError::Unauthenticated),
            "28 h after login, past the 24 h absolute limit"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn login_code_exchange_is_single_use() {
    bounded(async {
        let rig = Rig::new("local_login_code").await;
        let user = rig.user("ivan@example.test", None, PASSWORD).await;
        let root = rig.fx.h.root.clone();
        let result = rig
            .login
            .login("ivan@example.test", secret(PASSWORD), &here(), true)
            .await
            .unwrap();
        let LoginResult::Code(code) = result else {
            panic!("expected a code, got {result:?}");
        };
        assert!(rig.sessions.list(&root, user).await.unwrap().is_empty());

        let at = here();
        let racers = (0..8).map(|_| rig.login.exchange(code.clone(), &at));
        let outcomes = join_all(racers).await;
        let winners: Vec<_> = outcomes.iter().filter_map(|o| o.as_ref().ok()).collect();
        assert_eq!(winners.len(), 1, "{outcomes:?}");
        assert!(
            outcomes
                .iter()
                .filter(|o| o.is_err())
                .all(|o| *o == Err(LoginError::InvalidCredentials))
        );
        assert!(rig.authenticate(winners[0]).await.is_ok());
        assert_eq!(rig.sessions.list(&root, user).await.unwrap().len(), 1);

        assert_eq!(
            rig.login.exchange(code, &here()).await,
            Err(LoginError::InvalidCredentials)
        );
        assert_eq!(
            rig.login.exchange(secret("not a code"), &here()).await,
            Err(LoginError::InvalidCredentials)
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn bootstrap_sets_initial_password_and_admin_can_log_in() {
    bounded(async {
        let rig = Rig::new("local_bootstrap_login").await;
        let cfg = AuthConfig {
            master_key: Some(secret(MASTER)),
            ..AuthConfig::default()
        };
        let run = start(&rig.fx, "local_bootstrap_login", cfg).await;
        let bootstrapped = run
            .authenticator()
            .bootstrap(
                &secret(MASTER),
                "Boot-Admin@Example.test",
                &secret(PASSWORD),
                &Argon2Hasher::new(),
                IpAddr::from([10, 0, 0, 7]),
            )
            .await
            .unwrap();

        assert_eq!(
            rig.attempt("boot-admin@example.test", WRONG, &here()).await,
            Err(LoginError::InvalidCredentials)
        );
        let s = rig.session("  BOOT-ADMIN@example.test ", PASSWORD).await;
        let actor = rig.authenticate(&s).await.unwrap();
        assert_eq!(actor.subject.caller, Caller::Session { user: bootstrapped });
        assert!(actor.subject.grants.contains(&RoleGrant {
            role: Role::PlatformAdmin,
            scope: RoleScope::Platform,
        }));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn weaker_stored_hash_is_upgraded_without_ending_sessions() {
    bounded(async {
        let rig = Rig::new("local_rehash").await;
        let user = rig.user("judy@example.test", None, PASSWORD).await;
        let before = rig.session("judy@example.test", PASSWORD).await;
        let weaker = weak_phc(PASSWORD);
        sqlx::query!(
            "UPDATE users SET password_hash = $2 WHERE id = $1",
            to_uuid(user.ulid()),
            weaker
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();
        let epoch = rig.epoch(user).await;

        assert!(
            rig.attempt("judy@example.test", PASSWORD, &here())
                .await
                .is_ok()
        );

        let stored = rig.stored_hash(user).await.unwrap();
        assert!(
            stored.starts_with("$argon2id$v=19$m=19456,t=2,p=1$"),
            "{stored}"
        );
        assert_eq!(rig.epoch(user).await, epoch);
        assert!(rig.authenticate(&before).await.is_ok());
        assert!(
            rig.attempt("judy@example.test", PASSWORD, &here())
                .await
                .is_ok()
        );
    })
    .await;
}

fn weak_phc(password: &str) -> String {
    use argon2::password_hash::{PasswordHasher as _, SaltString};
    use argon2::{Algorithm, Argon2, Params, Version};
    let params = Params::new(8192, 2, 1, Some(32)).unwrap();
    let salt = SaltString::encode_b64(b"0123456789abcdef").unwrap();
    Argon2::new(Algorithm::Argon2id, Version::V0x13, params)
        .hash_password(password.as_bytes(), &salt)
        .unwrap()
        .to_string()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn login_ip_allowlist_refuses_other_addresses() {
    bounded(async {
        let rig = Rig::new("local_login_allowlist").await;
        rig.user("kate@example.test", None, PASSWORD).await;
        rig.settings(|s| s.login_ip_allowlist = Some(vec!["198.51.100.0/24".parse().unwrap()]))
            .await;

        assert_eq!(
            rig.attempt("kate@example.test", PASSWORD, &here()).await,
            Err(LoginError::IpNotAllowed)
        );
        assert!(
            rig.attempt("kate@example.test", PASSWORD, &ctx([198, 51, 100, 4]))
                .await
                .is_ok()
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn sessions_can_be_listed_and_revoked_by_their_owner_only() {
    bounded(async {
        let rig = Rig::new("local_session_admin").await;
        let alice = rig.user("alice2@example.test", None, PASSWORD).await;
        let bob = rig.user("bob2@example.test", None, PASSWORD).await;
        let a1 = rig.session("alice2@example.test", PASSWORD).await;
        let a2 = rig.session("alice2@example.test", PASSWORD).await;
        let b1 = rig.session("bob2@example.test", PASSWORD).await;
        let alice_actor = rig.authenticate(&a1).await.unwrap();
        let root = rig.fx.h.root.clone();

        assert_eq!(
            rig.sessions.list(&alice_actor, alice).await.unwrap().len(),
            2
        );
        assert_eq!(
            rig.sessions.list(&alice_actor, bob).await,
            Err(SessionError::Forbidden)
        );
        assert_eq!(rig.sessions.list(&root, alice).await.unwrap().len(), 2);
        assert_eq!(
            rig.sessions.revoke(&alice_actor, &session_hash(&b1)).await,
            Err(SessionError::Forbidden)
        );
        assert!(rig.authenticate(&b1).await.is_ok());

        rig.sessions
            .revoke(&alice_actor, &session_hash(&a2))
            .await
            .unwrap();
        assert_eq!(rig.authenticate(&a2).await, Err(AuthError::Unauthenticated));
        assert_eq!(
            rig.sessions.revoke(&alice_actor, &session_hash(&a2)).await,
            Err(SessionError::NotFound)
        );
        rig.sessions
            .revoke(&root, &session_hash(&b1))
            .await
            .unwrap();
        assert_eq!(rig.authenticate(&b1).await, Err(AuthError::Unauthenticated));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn org_admin_reaches_sessions_of_users_inside_the_organization_only() {
    bounded(async {
        let rig = Rig::new("local_session_org_admin").await;
        let org_a = rig.fx.org;
        let org_b = rig.fx.h.org("other-org").await;
        let team_a = rig.fx.h.team(org_a, "sessions-a").await;
        let team_b = rig.fx.h.team(org_b, "sessions-b").await;
        let admin = rig.user("oa-sess@example.test", None, PASSWORD).await;
        let oa = rig.fx.h.member(admin, org_a, None, Role::OrgAdmin).await;

        let inside = rig.user("in-a@example.test", None, PASSWORD).await;
        rig.fx
            .h
            .member(inside, org_a, Some(team_a), Role::Member)
            .await;
        let outside = rig.user("in-b@example.test", None, PASSWORD).await;
        rig.fx
            .h
            .member(outside, org_b, Some(team_b), Role::Member)
            .await;
        let both = rig.user("in-ab@example.test", None, PASSWORD).await;
        rig.fx
            .h
            .member(both, org_a, Some(team_a), Role::Member)
            .await;
        rig.fx
            .h
            .member(both, org_b, Some(team_b), Role::Member)
            .await;
        let platform = rig
            .user(
                "platform-sess@example.test",
                Some(Role::PlatformAdmin),
                PASSWORD,
            )
            .await;
        rig.fx
            .h
            .member(platform, org_a, Some(team_a), Role::Member)
            .await;

        let s_inside = rig.session("in-a@example.test", PASSWORD).await;
        let s_outside = rig.session("in-b@example.test", PASSWORD).await;
        let s_both = rig.session("in-ab@example.test", PASSWORD).await;
        let s_platform = rig.session("platform-sess@example.test", PASSWORD).await;

        assert_eq!(rig.sessions.list(&oa, inside).await.unwrap().len(), 1);
        assert_eq!(
            rig.sessions.list(&oa, outside).await,
            Err(SessionError::Forbidden),
            "a user of another organization"
        );
        assert_eq!(
            rig.sessions.list(&oa, both).await.unwrap().len(),
            1,
            "a user of this and another organization may be read"
        );
        assert_eq!(
            rig.sessions.list(&oa, platform).await,
            Err(SessionError::Forbidden),
            "a platform admin is out of reach"
        );
        assert_eq!(
            rig.sessions.list(&oa, UserId::new(Ulid::new())).await,
            Err(SessionError::Forbidden),
            "an unknown user looks like a user outside the organization"
        );

        for (session, why) in [
            (&s_outside, "another organization"),
            (&s_both, "a user who also holds roles elsewhere"),
            (&s_platform, "a platform admin"),
        ] {
            assert_eq!(
                rig.sessions.revoke(&oa, &session_hash(session)).await,
                Err(SessionError::Forbidden),
                "{why}"
            );
            assert!(rig.authenticate(session).await.is_ok(), "{why}");
        }
        rig.sessions
            .revoke(&oa, &session_hash(&s_inside))
            .await
            .unwrap();
        assert_eq!(
            rig.authenticate(&s_inside).await,
            Err(AuthError::Unauthenticated)
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn hibp_rejects_breached_password() {
    bounded(async {
        let Some(_) = litellm_test_suite::live::require(
            "app::identity::local::hibp_rejects_breached_password",
            &["LITELLM_TEST_NETWORK"],
        )
        .unwrap() else {
            return;
        };
        let rig = Rig::new("local_hibp").await;
        rig.user("liam@example.test", None, PASSWORD).await;
        rig.settings(|s| {
            s.password_policy = PasswordPolicy {
                min_len: 8,
                hibp: true,
            }
        })
        .await;
        let s = rig.session("liam@example.test", PASSWORD).await;
        let actor = rig.post(&s).await.unwrap();

        assert_eq!(
            rig.login
                .change_password(&actor, secret(PASSWORD), secret("password"), &here())
                .await,
            Err(LoginError::Breached)
        );
        assert!(
            rig.authenticate(&s).await.is_ok(),
            "a refused change keeps the session"
        );
        let unbreached = format!("{}-{}", Ulid::new(), Ulid::new());
        assert!(
            rig.login
                .change_password(&actor, secret(PASSWORD), secret(&unbreached), &here())
                .await
                .is_ok()
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn session_material_never_logged() {
    bounded(async {
        let logs = LogBuf::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .with_span_events(FmtSpan::FULL)
            .finish();
        let _guard = set_thread_default(subscriber);
        let rig = Rig::new("local_no_logging").await;
        rig.user("mona@example.test", None, PASSWORD).await;

        let failed = rig.attempt("mona@example.test", WRONG, &here()).await;
        let s = rig.session("mona@example.test", PASSWORD).await;
        let csrf_failure = rig
            .sessions
            .authenticate(&s.session_id, Some(&secret(WRONG)), None, true, &here())
            .await;
        assert_eq!(csrf_failure, Err(AuthError::CsrfFailed));
        let code = rig
            .login
            .login("mona@example.test", secret(PASSWORD), &here(), true)
            .await
            .unwrap();
        let LoginResult::Code(code) = code else {
            panic!("expected a code");
        };
        let exchanged = rig.login.exchange(code.clone(), &here()).await.unwrap();
        assert_eq!(rig.sessions.logout(&s.session_id).await, Ok(None));
        assert_eq!(rig.authenticate(&s).await, Err(AuthError::Unauthenticated));

        let text = logs.text();
        for event in ["login_failed", "session_issued", "csrf_failed"] {
            assert!(text.contains(event), "`{event}` was not logged");
        }
        let rendered = format!("{failed:?} {s:?} {exchanged:?} {code:?}");
        for secret_text in [
            PASSWORD,
            WRONG,
            s.session_id.expose(),
            s.csrf.expose(),
            exchanged.session_id.expose(),
            exchanged.csrf.expose(),
            code.expose(),
        ] {
            assert!(!text.contains(secret_text), "a secret reached the logs");
            assert!(
                !rendered.contains(secret_text),
                "a secret reached Debug output"
            );
        }
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn status_change_alone_invalidates_existing_sessions() {
    bounded(async {
        let rig = Rig::new("local_status_only").await;
        let user = rig.user("nina@example.test", None, PASSWORD).await;
        let s = rig.session("nina@example.test", PASSWORD).await;
        let epoch = rig.epoch(user).await;
        assert!(rig.post(&s).await.is_ok());

        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(user.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();

        assert_eq!(rig.epoch(user).await, epoch, "the epoch did not move");
        assert_eq!(rig.authenticate(&s).await, Err(AuthError::Unauthenticated));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn platform_admin_of_an_sso_enforced_org_is_still_allowlisted_and_throttled() {
    bounded(async {
        let rig = Rig::new("local_admin_controls").await;
        let org = rig.fx.org;
        let admin = rig
            .user(
                "root-three@example.test",
                Some(Role::PlatformAdmin),
                PASSWORD,
            )
            .await;
        rig.home_org(admin, org).await;
        let policy = OrgAuthPolicy {
            sso_enforced: true,
            allowed_providers: Vec::new(),
        };
        rig.identity
            .put_auth_policy(&audit(), org, &policy)
            .await
            .unwrap();
        rig.settings(|s| s.login_ip_allowlist = Some(vec!["198.51.100.0/24".parse().unwrap()]))
            .await;
        let inside = ctx([198, 51, 100, 4]);
        assert!(
            rig.attempt("root-three@example.test", PASSWORD, &inside)
                .await
                .is_ok(),
            "the exception is only from the organization policy"
        );

        assert_eq!(
            rig.attempt("root-three@example.test", PASSWORD, &here())
                .await,
            Err(LoginError::IpNotAllowed)
        );

        for n in 1..=9 {
            assert_eq!(
                rig.attempt(&format!("ghost{n}@example.test"), WRONG, &inside)
                    .await,
                Err(LoginError::InvalidCredentials)
            );
        }
        assert!(matches!(
            rig.attempt("ghost10@example.test", WRONG, &inside).await,
            Err(LoginError::Throttled { .. })
        ));
        assert!(
            matches!(
                rig.attempt("root-three@example.test", PASSWORD, &inside)
                    .await,
                Err(LoginError::Throttled { .. })
            ),
            "a banned source cannot log in as the platform admin either"
        );
    })
    .await;
}

#[derive(Default)]
struct StoreSwitches {
    down: AtomicBool,
    delete_down: AtomicBool,
    touch_finds_nothing: AtomicBool,
    touch_down: AtomicBool,
}

struct FlakyStore {
    inner: RedisSessionStore,
    switches: Arc<StoreSwitches>,
}

impl FlakyStore {
    fn reachable(&self) -> Result<(), SessionStoreError> {
        if self.switches.down.load(Ordering::SeqCst) {
            return Err(SessionStoreError::Unavailable);
        }
        Ok(())
    }
}

impl SessionStore for FlakyStore {
    async fn create(
        &self,
        h: &SessionHash,
        rec: &SessionRecord,
        ttl: Duration,
    ) -> Result<(), SessionStoreError> {
        self.reachable()?;
        self.inner.create(h, rec, ttl).await
    }

    async fn get(&self, h: &SessionHash) -> Result<Option<SessionRecord>, SessionStoreError> {
        self.reachable()?;
        self.inner.get(h).await
    }

    async fn touch(
        &self,
        h: &SessionHash,
        last_seen: jiff::Timestamp,
        ttl: Duration,
    ) -> Result<bool, SessionStoreError> {
        self.reachable()?;
        if self.switches.touch_down.load(Ordering::SeqCst) {
            return Err(SessionStoreError::Unavailable);
        }
        if self.switches.touch_finds_nothing.load(Ordering::SeqCst) {
            return Ok(false);
        }
        self.inner.touch(h, last_seen, ttl).await
    }

    async fn delete(&self, h: &SessionHash) -> Result<(), SessionStoreError> {
        self.reachable()?;
        if self.switches.delete_down.load(Ordering::SeqCst) {
            return Err(SessionStoreError::Unavailable);
        }
        self.inner.delete(h).await
    }

    async fn list_for_user(
        &self,
        user: UserId,
    ) -> Result<Vec<(SessionHash, SessionRecord)>, SessionStoreError> {
        self.reachable()?;
        self.inner.list_for_user(user).await
    }

    async fn delete_for_user(&self, user: UserId) -> Result<u64, SessionStoreError> {
        self.reachable()?;
        self.inner.delete_for_user(user).await
    }
}

type FlakySessions = Sessions<PgLoginRepo, FlakyStore, TestClock, PgIdentityRepo>;

async fn flaky_sessions(rig: &Rig) -> (FlakySessions, Arc<StoreSwitches>) {
    let switches = Arc::new(StoreSwitches::default());
    let client = connect(&rig.redis).await;
    let sessions = Sessions::new(
        Arc::new(rig.logins.clone()),
        FlakyStore {
            inner: RedisSessionStore::new(client, KeySpace::new(rig.redis.prefix())),
            switches: Arc::clone(&switches),
        },
        rig.directory.clone(),
        rig.fx.clock.clone(),
    );
    (sessions, switches)
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_session_store_outage_is_unavailable_never_unauthenticated() {
    bounded(async {
        let rig = Rig::new("local_store_outage").await;
        let user = rig
            .user("alice@example.test", Some(Role::PlatformAdmin), PASSWORD)
            .await;
        let (sessions, switches) = flaky_sessions(&rig).await;
        let live = sessions.issue(user, None, &here()).await.unwrap();
        let root = sessions
            .authenticate(&live.session_id, None, None, false, &here())
            .await
            .unwrap();

        switches.down.store(true, Ordering::SeqCst);

        assert_eq!(
            sessions.issue(user, None, &here()).await.err(),
            Some(LoginError::Unavailable)
        );
        assert_eq!(
            sessions
                .authenticate(&live.session_id, None, None, false, &here())
                .await
                .err(),
            Some(AuthError::Unavailable)
        );
        assert_eq!(
            sessions.logout(&live.session_id).await,
            Err(SessionError::Unavailable)
        );
        assert_eq!(
            sessions.list(&root, user).await.err(),
            Some(SessionError::Unavailable)
        );
        assert_eq!(
            sessions.revoke(&root, &session_hash(&live)).await,
            Err(SessionError::Unavailable)
        );

        switches.down.store(false, Ordering::SeqCst);
        switches.delete_down.store(true, Ordering::SeqCst);
        assert_eq!(
            sessions.logout(&live.session_id).await,
            Err(SessionError::Unavailable),
            "a session that cannot be deleted is not reported as logged out"
        );
        assert_eq!(
            sessions.revoke(&root, &session_hash(&live)).await,
            Err(SessionError::Unavailable)
        );
        switches.delete_down.store(false, Ordering::SeqCst);
        assert!(
            sessions
                .authenticate(&live.session_id, None, None, false, &here())
                .await
                .is_ok(),
            "the session survived the failed deletes"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn renewal_trouble_never_ends_a_session_but_a_vanished_one_is_unauthenticated() {
    bounded(async {
        let rig = Rig::new("local_renewal_trouble").await;
        let user = rig.user("alice@example.test", None, PASSWORD).await;
        let (sessions, switches) = flaky_sessions(&rig).await;
        let live = sessions.issue(user, None, &here()).await.unwrap();
        let here = here();
        let authenticate = || sessions.authenticate(&live.session_id, None, None, false, &here);

        rig.fx.clock.advance(SignedDuration::from_mins(2));
        switches.touch_finds_nothing.store(true, Ordering::SeqCst);
        assert_eq!(
            authenticate().await.err(),
            Some(AuthError::Unauthenticated),
            "the session vanished between the read and the renewal"
        );
        switches.touch_finds_nothing.store(false, Ordering::SeqCst);
        assert!(authenticate().await.is_ok());

        rig.fx.clock.advance(SignedDuration::from_mins(2));
        switches.touch_down.store(true, Ordering::SeqCst);
        assert!(
            authenticate().await.is_ok(),
            "a failed renewal keeps the session on its earlier deadline"
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_disabled_user_is_never_issued_a_session() {
    bounded(async {
        let rig = Rig::new("local_issue_disabled").await;
        let user = rig.user("alice@example.test", None, PASSWORD).await;
        sqlx::query!(
            "UPDATE users SET status = 'disabled' WHERE id = $1",
            to_uuid(user.ulid())
        )
        .execute(&rig.fx.h.pool)
        .await
        .unwrap();

        assert_eq!(
            rig.sessions.issue(user, None, &here()).await.err(),
            Some(LoginError::Disabled)
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn an_oversized_password_is_refused_without_being_hashed() {
    bounded(async {
        let capture = SpanCapture::install();
        let rig = Rig::new("local_oversized_password").await;
        rig.user("dan@example.test", None, PASSWORD).await;
        let base = capture.closed("password.verify").len();

        let refused = rig
            .attempt("dan@example.test", &"p".repeat(600), &here())
            .await;

        assert_eq!(refused, Err(LoginError::InvalidCredentials));
        assert_eq!(
            capture.closed("password.verify").len(),
            base,
            "no argon2 work is spent on a password no policy allows"
        );
        assert!(
            rig.attempt("dan@example.test", PASSWORD, &here())
                .await
                .is_ok()
        );
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn only_a_session_can_change_a_password() {
    bounded(async {
        let rig = Rig::new("local_change_password_caller").await;
        let master = Actor {
            subject: litellm_domain::authz::Subject {
                caller: Caller::MasterKey,
                grants: Vec::new(),
            },
            audit_id: "master".to_owned(),
        };

        let refused = rig
            .login
            .change_password(
                &master,
                secret(PASSWORD),
                secret("another correct horse battery staple"),
                &here(),
            )
            .await;

        assert_eq!(refused.err(), Some(LoginError::InvalidCredentials));
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_session_subject_read_failure_is_unavailable_and_keeps_the_session() {
    bounded(async {
        let rig = Rig::new("local_subject_outage").await;
        let user = rig.user("alice@example.test", None, PASSWORD).await;
        let switches = Arc::new(LoginSwitches::default());
        let sessions = Sessions::new(
            Arc::new(FlakyLogin::new(rig.logins.clone(), Arc::clone(&switches))),
            RedisSessionStore::new(connect(&rig.redis).await, KeySpace::new(rig.redis.prefix())),
            rig.directory.clone(),
            rig.fx.clock.clone(),
        );
        let live = sessions.issue(user, None, &here()).await.unwrap();

        LoginSwitches::set(&switches.session_subject, true);
        assert_eq!(
            sessions.issue(user, None, &here()).await.err(),
            Some(LoginError::Unavailable)
        );
        assert_eq!(
            sessions
                .authenticate(&live.session_id, None, None, false, &here())
                .await
                .err(),
            Some(AuthError::Unavailable),
            "an unreadable user row never reads as an unknown session"
        );

        LoginSwitches::set(&switches.session_subject, false);
        assert!(
            sessions
                .authenticate(&live.session_id, None, None, false, &here())
                .await
                .is_ok(),
            "the session survived the outage"
        );
    })
    .await;
}
