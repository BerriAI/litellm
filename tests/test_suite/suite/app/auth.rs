//! Virtual-key authentication, the principal cache and its invalidation, the negative cache and
//! failure throttling, bootstrap and break-glass, and the admin role source (plan Task 19;
//! design §8.1; D17, D18, D29, D35).

use std::collections::BTreeSet;
use std::net::IpAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use jiff::SignedDuration;
use litellm_app::UlidGen;
use litellm_app::admin::keys::OwnerRef;
use litellm_app::auth::bootstrap::BootstrapState;
use litellm_app::auth::{AuthConfig, AuthError, Authenticator, Credentials, Principal};
use litellm_app::config::{ReloadConfig, Reloader, ReloaderEvent, SnapshotHandle};
use litellm_domain::authz::{
    Action, AdminResource, Caller, Decision, KeyScope, Role, RoleGrant, RoleScope, Target,
    authorize,
};
use litellm_domain::ids::{ApiKeyId, EventId, OrgId, ServiceAccountId, UserId};
use litellm_domain::keys::KeyHash;
use litellm_domain::limits::{Budget, BudgetPeriod, LimitPolicy, LimitScope, ScopeKind};
use litellm_domain::money::Money;
use litellm_domain::state::api_key::ApiKeyEvent;
use litellm_infra_identity::Argon2Hasher;
use litellm_infra_postgres::auth::PgPrincipalRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_postgres::revision::{bump, read_all};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_redis::{KeySpace, RedisClient, RedisConfig, RedisLimiter, RedisMode};
use litellm_ports::auth::{
    AuthRepoError, ExternalServiceAccount, ExternalUser, PrincipalRecord, PrincipalRepo,
};
use litellm_ports::clock::Clock;
use litellm_ports::config::ConfigScope;
use litellm_ports::keys::{Issued, KeyRepo};
use litellm_ports::tenancy::{
    Actor, AuditActorKind, AuditEntry, LimitTarget, NewMembership, NewServiceAccount,
};
use litellm_test_suite::pg::test_pool_sizes;
use litellm_test_suite::redis::TestRedis;
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::json;
use tokio::sync::broadcast;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::keys::{Fx, TestClock, body, fixture, request};
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

const DEADLINE: Duration = Duration::from_secs(120);
/// 37 characters, not shaped like a virtual key.
const MASTER: &str = "master-break-glass-test-key-000000001";
/// The initial password of the bootstrapped administrator.
const ADMIN_PASSWORD: &str = "initial-admin-password";
/// A stored hash for tests that call the repository directly.
const PASSWORD_HASH: &str = litellm_domain::identity::password::DUMMY_PHC;

fn admin_password() -> SecretValue {
    SecretValue::new(ADMIN_PASSWORD)
}

/// The real repository, counting `by_hash` round trips (the lookups that reach PostgreSQL).
#[derive(Clone)]
pub(crate) struct CountingRepo {
    inner: PgPrincipalRepo,
    lookups: Arc<AtomicUsize>,
}

impl PrincipalRepo for CountingRepo {
    async fn by_hash(&self, h: &KeyHash) -> Result<Option<PrincipalRecord>, AuthRepoError> {
        self.lookups.fetch_add(1, Ordering::SeqCst);
        self.inner.by_hash(h).await
    }

    async fn by_key_id(&self, id: ApiKeyId) -> Result<Option<PrincipalRecord>, AuthRepoError> {
        self.inner.by_key_id(id).await
    }

    async fn external_user(&self, id: UserId) -> Result<Option<ExternalUser>, AuthRepoError> {
        self.inner.external_user(id).await
    }

    async fn external_service_account(
        &self,
        id: ServiceAccountId,
    ) -> Result<Option<ExternalServiceAccount>, AuthRepoError> {
        self.inner.external_service_account(id).await
    }

    async fn bootstrap_state(&self) -> Result<BootstrapState, AuthRepoError> {
        self.inner.bootstrap_state().await
    }

    async fn bootstrap(
        &self,
        audit: &AuditEntry,
        user: UserId,
        email: &str,
        password_hash: &str,
        platform_org: OrgId,
        platform_team: litellm_domain::ids::TeamId,
    ) -> Result<(), AuthRepoError> {
        self.inner
            .bootstrap(
                audit,
                user,
                email,
                password_hash,
                platform_org,
                platform_team,
            )
            .await
    }

    async fn record_break_glass(
        &self,
        audit: &AuditEntry,
    ) -> Result<BootstrapState, AuthRepoError> {
        self.inner.record_break_glass(audit).await
    }
}

pub(super) type TestAuth = Authenticator<CountingRepo, RedisLimiter, TestClock, UlidGen>;

/// A running reloader and authenticator over the fixture's database.
pub(super) struct Running {
    auth: Arc<TestAuth>,
    lookups: Arc<AtomicUsize>,
    events: broadcast::Receiver<ReloaderEvent>,
    pub(super) handle: SnapshotHandle,
    config_deadline: Duration,
    listen: String,
    shutdown: CancellationToken,
    tasks: Vec<JoinHandle<()>>,
    _redis: TestRedis,
}

pub(super) async fn start(fx: &Fx, case: &str, cfg: AuthConfig) -> Running {
    start_with(fx, case, cfg, false).await
}

/// `unreachable_redis`: the limiter's client points at a closed port, so every counter call fails.
async fn start_with(fx: &Fx, case: &str, cfg: AuthConfig, unreachable_redis: bool) -> Running {
    let listen = format!("litellm-test-auth-listen-{}", Ulid::new());
    let source =
        PgSnapshotSource::new(&fx.h.pools, SecretValue::new(fx.h.db.url()), listen.clone());
    let (mut reloader, handle) = Reloader::new(
        source,
        PgCatalogStore::new(&fx.h.pools, Arc::new(UlidGen)),
        fx.clock.clone(),
        ReloadConfig {
            check_interval: Duration::from_secs(3600),
            deadline: DEADLINE,
        },
    );
    let events = reloader.events();
    reloader.start().await.unwrap();
    let redis = TestRedis::new(case).unwrap();
    let client = if unreachable_redis {
        let port = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        RedisClient::connect_lazy(RedisConfig::new(RedisMode::Single {
            url: SecretValue::new(format!("redis://127.0.0.1:{port}")),
        }))
    } else {
        connect(&redis).await
    };
    let limiter = RedisLimiter::new(
        client,
        KeySpace::new(redis.prefix()),
        Duration::from_secs(30),
    );
    let lookups = Arc::new(AtomicUsize::new(0));
    let config_deadline = cfg.config_deadline;
    let repo = CountingRepo {
        inner: PgPrincipalRepo::new(&fx.h.pools),
        lookups: Arc::clone(&lookups),
    };
    let auth = Arc::new(
        Authenticator::new(
            repo,
            limiter,
            handle.clone(),
            fx.clock.clone(),
            UlidGen,
            cfg,
        )
        .unwrap(),
    );
    let shutdown = CancellationToken::new();
    let follower = {
        let auth = Arc::clone(&auth);
        let token = shutdown.clone();
        tokio::spawn(async move { auth.run_invalidation(token).await })
    };
    let reload = tokio::spawn(reloader.run(shutdown.clone()));
    // Let the follower subscribe before the first request.
    tokio::task::yield_now().await;
    Running {
        auth,
        lookups,
        events,
        handle,
        config_deadline,
        listen,
        shutdown,
        tasks: vec![follower, reload],
        _redis: redis,
    }
}

impl Running {
    fn lookups(&self) -> usize {
        self.lookups.load(Ordering::SeqCst)
    }

    pub(super) fn authenticator(&self) -> Arc<TestAuth> {
        Arc::clone(&self.auth)
    }

    pub(super) async fn auth(&self, secret: &SecretValue) -> Result<Arc<Principal>, AuthError> {
        self.auth
            .authenticate_key(&Credentials::Bearer(secret.clone()), ip(1))
            .await
    }

    /// Retries until `done` holds for the result or `within` passes; returns the last result.
    pub(super) async fn auth_until(
        &self,
        secret: &SecretValue,
        within: Duration,
        done: impl Fn(&Result<Arc<Principal>, AuthError>) -> bool,
    ) -> Result<Arc<Principal>, AuthError> {
        let deadline = Instant::now() + within;
        loop {
            let r = self.auth(secret).await;
            if done(&r) || Instant::now() >= deadline {
                return r;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn next_event(&mut self, wanted: impl Fn(&ReloaderEvent) -> bool) {
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(10), self.events.recv())
                .await
                .unwrap()
                .unwrap();
            if wanted(&ev) {
                return;
            }
        }
    }

    /// Waits until the applied snapshot carries every revision the database holds now and is
    /// admissible at the fixture clock's now. Events only wake the check: the feed still holds
    /// reloads published earlier (the startup `FullLoaded` first), so a matching event alone does
    /// not prove that a later write was applied.
    pub(super) async fn caught_up(&mut self, fx: &Fx) {
        let mut conn = fx.h.pool.acquire().await.unwrap();
        let target = read_all(&mut conn).await.unwrap();
        drop(conn);
        while !(self.handle.load().revisions == target
            && self
                .handle
                .is_admissible(fx.clock.now(), self.config_deadline))
        {
            tokio::time::timeout(Duration::from_secs(10), self.events.recv())
                .await
                .unwrap()
                .unwrap();
        }
    }

    pub(super) async fn stop(self) {
        self.shutdown.cancel();
        for task in self.tasks {
            task.await.unwrap();
        }
    }
}

fn ip(n: u8) -> IpAddr {
    IpAddr::from([10, 0, 0, n])
}

/// A well-formed key that was never issued.
pub(super) fn random_key() -> SecretValue {
    let a = Ulid::new().to_string();
    let b = Ulid::new().to_string();
    SecretValue::new(format!("sk-{}-{}{}", &a[18..], &b[..26], &a[..6]))
}

fn monthly(units: i64) -> LimitPolicy {
    LimitPolicy {
        budget: Some(Budget {
            hard_limit: Some(Money::new(Decimal::from(units))),
            soft_limit: None,
            period: BudgetPeriod::Month,
        }),
        ..LimitPolicy::default()
    }
}

fn master_cfg(break_glass: bool) -> AuthConfig {
    AuthConfig {
        break_glass,
        master_key: Some(SecretValue::new(MASTER)),
        ..AuthConfig::default()
    }
}

async fn issue_scoped(fx: &Fx, actor: &Actor, owner: UserId, scopes: &[KeyScope]) -> Issued {
    let mut req = request(fx.team, OwnerRef::User(owner));
    req.scopes = scopes.iter().copied().collect();
    fx.keys
        .create(actor, req, &Ulid::new().to_string(), &body("scoped"))
        .await
        .unwrap()
}

async fn bump_team_blocked(fx: &Fx, blocked: bool) {
    let mut tx = fx.h.pool.begin().await.unwrap();
    sqlx::query!(
        "UPDATE teams SET blocked = $2, version = version + 1 WHERE id = $1",
        to_uuid(fx.team.ulid()),
        blocked
    )
    .execute(&mut *tx)
    .await
    .unwrap();
    bump(&mut tx, &ConfigScope::Org(fx.org)).await.unwrap();
    tx.commit().await.unwrap();
}

async fn master_audit_rows(fx: &Fx) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log a
             JOIN event_outbox e ON e.event_id = a.id AND e.kind = 'admin_audit'
            WHERE a.actor_kind = 'master_key'"#
    )
    .fetch_one(&fx.h.pool)
    .await
    .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn valid_key_yields_principal_with_effective_limits() {
    bounded(async {
        let fx = fixture("auth_valid_key").await;
        fx.h.tenancy
            .set_limit_policy(&fx.h.root, LimitTarget::Team(fx.team), Some(monthly(50)), 1)
            .await
            .unwrap();
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "auth_valid_key", AuthConfig::default()).await;

        let p = run.auth(&issued.secret).await.unwrap();
        assert_eq!(p.key, Some(issued.key));
        assert_eq!(p.team, fx.team);
        assert_eq!(p.org, fx.org);
        assert_eq!(p.user, Some(fx.owner));
        assert_eq!(p.scopes, BTreeSet::from([KeyScope::Inference]));
        assert_eq!(p.facts.team.policy, Some(monthly(50)));
        assert_eq!(
            p.facts.team.scope,
            LimitScope::owner(ScopeKind::Team, fx.team.to_string())
        );
        assert_eq!(
            p.facts.key.as_ref().map(|k| k.scope.clone()),
            Some(LimitScope::owner(ScopeKind::Key, issued.key.to_string()))
        );
        assert_eq!(p.facts.org.scope.kind, ScopeKind::Org);
        assert_eq!(
            p.facts.membership.as_ref().map(|m| m.scope.kind),
            Some(ScopeKind::Membership)
        );
        assert!(p.project.is_none() && p.facts.end_user.is_none());
        assert_eq!(p.snapshot_generation, run.handle.load().generation);
        assert_eq!(
            p.subject.grants,
            vec![RoleGrant {
                role: Role::Member,
                scope: RoleScope::Team(fx.team)
            }]
        );
        // Cached: the second call does not reach PostgreSQL.
        assert_eq!(run.auth(&issued.secret).await.unwrap(), p);
        assert_eq!(run.lookups(), 1);
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn header_variants_are_equivalent() {
    bounded(async {
        let fx = fixture("auth_headers").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "auth_headers", AuthConfig::default()).await;
        let s = &issued.secret;
        let mut seen = Vec::new();
        for creds in [
            Credentials::Bearer(s.clone()),
            Credentials::XApiKey(s.clone()),
            Credentials::XLitellmApiKey(s.clone()),
        ] {
            seen.push(run.auth.authenticate_key(&creds, ip(1)).await.unwrap());
        }
        assert!(seen.iter().all(|p| **p == *seen[0]));
        assert_eq!(seen[0].key, Some(issued.key));
        assert_eq!(run.lookups(), 1);
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn malformed_token_never_queries_pg() {
    bounded(async {
        let fx = fixture("auth_malformed").await;
        let run = start(&fx, "auth_malformed", AuthConfig::default()).await;
        for bad in [
            "abc",
            "sk-abc",
            "sk-ABCDEFGH-short",
            "sk-ABCDEFG!-0123456789abcdefghij0123456789ab",
        ] {
            assert_eq!(
                run.auth(&SecretValue::new(bad)).await,
                Err(AuthError::Unauthenticated)
            );
        }
        assert_eq!(run.lookups(), 0);
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unknown_hash_is_negatively_cached() {
    bounded(async {
        let fx = fixture("auth_negative").await;
        let cfg = AuthConfig {
            negative_ttl: Duration::from_millis(300),
            ..AuthConfig::default()
        };
        let run = start(&fx, "auth_negative", cfg).await;
        let unknown = random_key();
        assert_eq!(run.auth(&unknown).await, Err(AuthError::Unauthenticated));
        assert_eq!(run.lookups(), 1);
        assert_eq!(run.auth(&unknown).await, Err(AuthError::Unauthenticated));
        assert_eq!(
            run.lookups(),
            1,
            "the second attempt is answered by the negative cache"
        );
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert_eq!(run.auth(&unknown).await, Err(AuthError::Unauthenticated));
        assert_eq!(
            run.lookups(),
            2,
            "after the negative TTL the hash is looked up again"
        );
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn failure_flood_from_one_ip_is_throttled() {
    bounded(async {
        let fx = fixture("auth_flood").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "auth_flood", AuthConfig::default()).await;
        for n in 1..=20 {
            assert_eq!(
                run.auth(&random_key()).await,
                Err(AuthError::Unauthenticated),
                "failure {n}"
            );
        }
        assert_eq!(run.lookups(), 20);
        let throttled = run.auth(&random_key()).await;
        assert!(
            matches!(throttled, Err(AuthError::Throttled { retry_after }) if retry_after.secs >= 1),
            "{throttled:?}"
        );
        // The throttled IP is refused before PostgreSQL, even with a valid key.
        assert!(matches!(
            run.auth(&issued.secret).await,
            Err(AuthError::Throttled { .. })
        ));
        assert_eq!(run.lookups(), 20);
        // Another source is not affected.
        let other = run
            .auth
            .authenticate_key(&Credentials::Bearer(issued.secret.clone()), ip(2))
            .await
            .unwrap();
        assert_eq!(other.key, Some(issued.key));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn revoked_key_stops_after_invalidation() {
    bounded(async {
        let fx = fixture("auth_revoked").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "auth_revoked", AuthConfig::default()).await;
        run.auth(&issued.secret).await.unwrap();
        run.auth(&issued.secret).await.unwrap();
        assert_eq!(run.lookups(), 1, "cached");

        let revoked_at = Instant::now();
        fx.keys.revoke(&fx.member, issued.key).await.unwrap();
        let r = run
            .auth_until(&issued.secret, Duration::from_secs(1), |r| r.is_err())
            .await;
        assert_eq!(r, Err(AuthError::Unauthenticated));
        assert!(revoked_at.elapsed() <= Duration::from_secs(1));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn listen_loss_clears_cache_and_refuses_until_reload() {
    bounded(async {
        let fx = fixture("auth_listen_loss").await;
        let issued = fx.issue("k-1").await;
        let mut run = start(&fx, "auth_listen_loss", AuthConfig::default()).await;
        run.auth(&issued.secret).await.unwrap();

        // Hold the full reload that follows the loss: it reads `model_groups`.
        let mut blocker = fx.h.pool.begin().await.unwrap();
        sqlx::query!("LOCK TABLE model_groups IN ACCESS EXCLUSIVE MODE")
            .execute(&mut *blocker)
            .await
            .unwrap();
        let killed = litellm_test_suite::pg::terminate_own_backends(&fx.h.db, &run.listen)
            .await
            .unwrap();
        assert_eq!(killed, 1);
        run.next_event(|e| *e == ReloaderEvent::Lost).await;
        fx.keys.revoke(&fx.member, issued.key).await.unwrap();

        assert_eq!(run.auth(&issued.secret).await, Err(AuthError::NotReady));
        blocker.rollback().await.unwrap();
        run.next_event(|e| matches!(e, ReloaderEvent::FullLoaded(_)))
            .await;
        assert_eq!(
            run.auth(&issued.secret).await,
            Err(AuthError::Unauthenticated)
        );
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn rotating_key_authenticates_until_grace_elapses() {
    bounded(async {
        let fx = fixture("auth_rotating").await;
        let old = fx.issue("k-1").await;
        let mut run = start(&fx, "auth_rotating", AuthConfig::default()).await;
        run.auth(&old.secret).await.unwrap();
        let new = fx
            .keys
            .rotate(&fx.member, old.key, "rot-1", &json!({}))
            .await
            .unwrap();
        assert_eq!(run.auth(&old.secret).await.unwrap().key, Some(old.key));
        assert_eq!(run.auth(&new.secret).await.unwrap().key, Some(new.key));
        // The rotation's reload is applied, so the reloader holds no connection below.
        run.caught_up(&fx).await;

        fx.clock
            .advance(SignedDuration::from_hours(24) + SignedDuration::from_secs(1));
        // Last confirmed a day ago: not admissible until the next reload confirms it.
        assert_eq!(run.auth(&old.secret).await, Err(AuthError::NotReady));
        // Hold the reload that follows the lifecycle change: it reads `model_groups`.
        let mut blocker = fx.h.pool.begin().await.unwrap();
        sqlx::query!("LOCK TABLE model_groups IN ACCESS EXCLUSIVE MODE")
            .execute(&mut *blocker)
            .await
            .unwrap();
        let (lock, lease) = fx.lease().await;
        let applied = fx
            .repo
            .apply_lifecycle(
                EventId::new(Ulid::new()),
                old.key,
                ApiKeyEvent::GraceElapsed,
                &lease,
                fx.clock.now(),
            )
            .await
            .unwrap();
        lock.close().await;
        assert!(applied);
        assert_eq!(run.auth(&old.secret).await, Err(AuthError::NotReady));
        blocker.rollback().await.unwrap();
        run.caught_up(&fx).await;
        assert_eq!(run.auth(&old.secret).await, Err(AuthError::Unauthenticated));
        assert_eq!(run.auth(&new.secret).await.unwrap().key, Some(new.key));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn blocked_team_or_disabled_owner_rejects() {
    bounded(async {
        let fx = fixture("auth_blocked").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "auth_blocked", AuthConfig::default()).await;
        run.auth(&issued.secret).await.unwrap();

        bump_team_blocked(&fx, true).await;
        let r = run
            .auth_until(&issued.secret, Duration::from_secs(2), |r| r.is_err())
            .await;
        assert_eq!(r, Err(AuthError::Forbidden));
        bump_team_blocked(&fx, false).await;
        let r = run
            .auth_until(&issued.secret, Duration::from_secs(2), |r| r.is_ok())
            .await;
        assert_eq!(r.unwrap().key, Some(issued.key));

        fx.h.tenancy
            .disable_user(&fx.h.root, fx.owner)
            .await
            .unwrap();
        let r = run
            .auth_until(&issued.secret, Duration::from_secs(2), |r| r.is_err())
            .await;
        assert_eq!(r, Err(AuthError::Unauthenticated));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn admin_role_follows_current_user_role() {
    bounded(async {
        let fx = fixture("auth_admin_role").await;
        let boss = fx.h.user("boss@example.test", None).await;
        let org_level =
            fx.h.tenancy
                .add_membership(
                    &fx.h.root,
                    NewMembership {
                        user: boss,
                        org: fx.org,
                        team: None,
                        project: None,
                        role: Role::OrgAdmin,
                    },
                )
                .await
                .unwrap();
        fx.h.member(boss, fx.org, Some(fx.team), Role::Member).await;
        let key = issue_scoped(
            &fx,
            &fx.h.root,
            boss,
            &[KeyScope::AdminRead, KeyScope::AdminWrite],
        )
        .await;
        let run = start(&fx, "auth_admin_role", AuthConfig::default()).await;
        let creds = Credentials::XApiKey(key.secret.clone());

        let actor = run
            .auth
            .authenticate_key_admin(&creds, ip(1))
            .await
            .unwrap()
            .actor;
        assert_eq!(actor.audit_id, key.key.to_string());
        assert!(actor.subject.grants.contains(&RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(fx.org)
        }));
        let org_write = Target {
            org: Some(fx.org),
            ..Target::default()
        };
        let teams = Action::Write(AdminResource::Teams);
        assert_eq!(
            authorize(&actor.subject, &teams, &org_write),
            Decision::Allow
        );
        fx.h.tenancy
            .remove_member(&fx.h.root, org_level)
            .await
            .unwrap();
        let actor = run
            .auth
            .authenticate_key_admin(&creds, ip(1))
            .await
            .unwrap()
            .actor;
        assert_eq!(
            actor.subject.grants,
            vec![RoleGrant {
                role: Role::Member,
                scope: RoleScope::Team(fx.team)
            }]
        );
        assert!(matches!(
            authorize(&actor.subject, &teams, &org_write),
            Decision::Deny(_)
        ));

        // A ServiceAccount key acts with the role bound at issue, at the key's team.
        let sa =
            fx.h.tenancy
                .create_service_account(
                    &fx.admin,
                    NewServiceAccount {
                        team: fx.team,
                        name: "bot".to_owned(),
                        role: Role::Member,
                    },
                )
                .await
                .unwrap();
        let mut req = request(fx.team, OwnerRef::ServiceAccount(sa));
        req.scopes = BTreeSet::from([KeyScope::AdminRead]);
        let sa_key = fx
            .keys
            .create(&fx.admin, req, "sa-1", &body("sa"))
            .await
            .unwrap();
        let actor = run
            .auth
            .authenticate_key_admin(&Credentials::Bearer(sa_key.secret.clone()), ip(1))
            .await
            .unwrap()
            .actor;
        assert_eq!(
            actor.subject.grants,
            vec![RoleGrant {
                role: Role::Member,
                scope: RoleScope::Team(fx.team)
            }]
        );
        assert!(matches!(
            actor.subject.caller,
            Caller::Key {
                owner_user: None,
                ..
            }
        ));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn bootstrap_once_then_master_key_is_break_glass_only() {
    bounded(async {
        let fx = fixture("auth_bootstrap").await;
        let run = start(&fx, "auth_bootstrap", master_cfg(true)).await;
        let master = SecretValue::new(MASTER);
        let as_master = Credentials::Bearer(master.clone());

        assert_eq!(
            run.auth.bootstrap_state().await.unwrap(),
            BootstrapState::Uninitialized
        );
        // Before bootstrap the master key administers nothing.
        assert_eq!(
            run.auth.authenticate_key_admin(&as_master, ip(1)).await,
            Err(AuthError::Forbidden)
        );
        assert_eq!(
            run.auth
                .bootstrap(
                    &SecretValue::new("sk-wrong"),
                    "admin@example.com",
                    &admin_password(),
                    &Argon2Hasher::new(),
                    ip(1),
                )
                .await,
            Err(AuthError::Unauthenticated)
        );
        assert!(matches!(
            run.auth
                .bootstrap(
                    &master,
                    "admin@example.com",
                    &SecretValue::new("short"),
                    &Argon2Hasher::new(),
                    ip(1),
                )
                .await,
            Err(AuthError::Validation(_))
        ));
        assert_eq!(
            run.auth.bootstrap_state().await.unwrap(),
            BootstrapState::Uninitialized,
            "a rejected password creates nothing"
        );
        let admin = run
            .auth
            .bootstrap(
                &master,
                "admin@example.com",
                &admin_password(),
                &Argon2Hasher::new(),
                ip(1),
            )
            .await
            .unwrap();
        assert_eq!(
            run.auth.bootstrap_state().await.unwrap(),
            BootstrapState::Initialized
        );
        let row = sqlx::query!(
            r#"SELECT u.platform_role, b.initialized_by_user_id,
                      (SELECT count(*) FROM organizations o JOIN teams t ON t.org_id = o.id
                        WHERE o.name = 'platform-system' AND o.is_system
                          AND t.name = 'platform-system' AND t.is_system) AS "system!"
                 FROM users u JOIN bootstrap_state b ON b.initialized_by_user_id = u.id
                WHERE u.email = 'admin@example.com'"#
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(row.platform_role.as_deref(), Some("platform_admin"));
        let stored = sqlx::query_scalar!(
            "SELECT password_hash FROM users WHERE id = $1",
            to_uuid(admin.ulid())
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap()
        .unwrap();
        assert!(
            stored.starts_with("$argon2id$v=19$m=19456,t=2,p=1$"),
            "{stored}"
        );
        assert!(!stored.contains(ADMIN_PASSWORD));
        assert_eq!(row.initialized_by_user_id, to_uuid(admin.ulid()));
        assert_eq!(row.system, 1);
        assert_eq!(master_audit_rows(&fx).await, 1, "bootstrap is audited");
        assert_eq!(
            run.auth
                .bootstrap(
                    &master,
                    "second@example.com",
                    &admin_password(),
                    &Argon2Hasher::new(),
                    ip(1),
                )
                .await,
            Err(AuthError::Conflict)
        );

        // Break-glass enabled: a platform admin for administration, audited every time.
        let actor = run
            .auth
            .authenticate_key_admin(&as_master, ip(1))
            .await
            .unwrap()
            .actor;
        assert_eq!(actor.subject.caller, Caller::MasterKey);
        assert_eq!(
            authorize(
                &actor.subject,
                &Action::Write(AdminResource::Organizations),
                &Target::default()
            ),
            Decision::Allow
        );
        assert!(matches!(
            authorize(&actor.subject, &Action::Inference, &Target::default()),
            Decision::Deny(_)
        ));
        assert_eq!(master_audit_rows(&fx).await, 2);
        // Never inference: an unknown credential like any other.
        assert_eq!(run.auth(&master).await, Err(AuthError::Unauthenticated));
        run.stop().await;

        // Break-glass disabled.
        let run = start(&fx, "auth_bootstrap_off", master_cfg(false)).await;
        assert_eq!(
            run.auth.authenticate_key_admin(&as_master, ip(1)).await,
            Err(AuthError::Forbidden)
        );
        assert_eq!(run.auth(&master).await, Err(AuthError::Unauthenticated));
        assert_eq!(
            master_audit_rows(&fx).await,
            2,
            "a refused use writes nothing"
        );
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pending_claim_never_authenticates() {
    bounded(async {
        let fx = fixture("auth_pending").await;
        let old = fx.issue("k-1").await;
        let (lock, lease) = fx.lease().await;
        let pending = fx.pending(&lease, old.key).await;
        lock.close().await;
        let run = start(&fx, "auth_pending", AuthConfig::default()).await;

        // The pending record has no secret, so no presented key can ever resolve to it.
        let hashed = sqlx::query_scalar!(
            r#"SELECT key_hash IS NOT NULL AS "hashed!" FROM api_keys WHERE id = $1"#,
            to_uuid(pending.ulid())
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert!(!hashed);
        assert_eq!(run.auth(&old.secret).await.unwrap().key, Some(old.key));

        // Once claimed it authenticates as itself, and only with the newly issued secret.
        let claimed = fx
            .keys
            .claim(&fx.member, pending, "claim-1", &json!({}))
            .await
            .unwrap();
        let p = run
            .auth_until(&claimed.secret, Duration::from_secs(2), |r| r.is_ok())
            .await
            .unwrap();
        assert_eq!(p.key, Some(pending));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn master_key_guessing_is_throttled_and_not_an_oracle() {
    bounded(async {
        let fx = fixture("auth_master_guess").await;
        let short = AuthConfig {
            master_key: Some(SecretValue::new("too-short-master-key")),
            ..AuthConfig::default()
        };
        let source = PgSnapshotSource::new(
            &fx.h.pools,
            SecretValue::new(fx.h.db.url()),
            "litellm-test-auth-short".to_owned(),
        );
        let (_reloader, handle) = Reloader::new(
            source,
            PgCatalogStore::new(&fx.h.pools, Arc::new(UlidGen)),
            fx.clock.clone(),
            ReloadConfig::default(),
        );
        let redis = TestRedis::new("auth_master_guess_short").unwrap();
        let limiter = RedisLimiter::new(
            connect(&redis).await,
            KeySpace::new(redis.prefix()),
            Duration::from_secs(30),
        );
        let refused = Authenticator::new(
            PgPrincipalRepo::new(&fx.h.pools),
            limiter,
            handle,
            fx.clock.clone(),
            UlidGen,
            short,
        );
        assert!(matches!(refused, Err(AuthError::Validation(_))));

        let run = start(&fx, "auth_master_guess", master_cfg(true)).await;
        let master = SecretValue::new(MASTER);
        let guess = |n: u32| SecretValue::new(format!("not-the-master-key-guess-{n:010}"));

        // Inference never compares against the master key: same answer as a random key.
        let as_master = run.auth(&master).await;
        assert_eq!(as_master, Err(AuthError::Unauthenticated));
        assert_eq!(as_master, run.auth(&random_key()).await);

        // Administration: 20 failed guesses answer 401, the 21st and even the real key 429.
        for n in 1..=20 {
            let r = run
                .auth
                .authenticate_key_admin(&Credentials::Bearer(guess(n)), ip(7))
                .await;
            assert_eq!(r.map(|_| ()), Err(AuthError::Unauthenticated), "guess {n}");
        }
        for creds in [
            Credentials::Bearer(guess(21)),
            Credentials::Bearer(master.clone()),
        ] {
            assert!(matches!(
                run.auth.authenticate_key_admin(&creds, ip(7)).await,
                Err(AuthError::Throttled { .. })
            ));
        }

        // Bootstrap likewise counts wrong master keys per source IP.
        for n in 1..=20 {
            assert_eq!(
                run.auth
                    .bootstrap(
                        &guess(n),
                        "admin@example.com",
                        &admin_password(),
                        &Argon2Hasher::new(),
                        ip(8),
                    )
                    .await,
                Err(AuthError::Unauthenticated),
                "guess {n}"
            );
        }
        for key in [guess(21), master.clone()] {
            assert!(matches!(
                run.auth
                    .bootstrap(
                        &key,
                        "admin@example.com",
                        &admin_password(),
                        &Argon2Hasher::new(),
                        ip(8),
                    )
                    .await,
                Err(AuthError::Throttled { .. })
            ));
        }
        assert_eq!(
            run.auth.bootstrap_state().await.unwrap(),
            BootstrapState::Uninitialized
        );
        assert_eq!(
            run.lookups(),
            1,
            "only the random inference key reached PostgreSQL"
        );
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_without_inference_scope_is_forbidden_for_inference() {
    bounded(async {
        let fx = fixture("auth_no_inference").await;
        let admin_only = issue_scoped(&fx, &fx.h.root, fx.owner, &[KeyScope::AdminRead]).await;
        let run = start(&fx, "auth_no_inference", AuthConfig::default()).await;
        assert_eq!(
            run.auth(&admin_only.secret).await,
            Err(AuthError::Forbidden)
        );
        assert_eq!(
            run.auth(&admin_only.secret).await,
            Err(AuthError::Forbidden)
        );
        assert_eq!(run.lookups(), 2, "a refused principal is never cached");
        // The same key still administers.
        let actor = run
            .auth
            .authenticate_key_admin(&Credentials::Bearer(admin_only.secret.clone()), ip(1))
            .await
            .unwrap()
            .actor;
        assert_eq!(actor.audit_id, admin_only.key.to_string());
        run.stop().await;
    })
    .await;
}

/// `count` unknown, well-formed keys sharing `prefix`.
fn same_prefix_failures(prefix: &str, count: u8) -> Vec<SecretValue> {
    (0..count)
        .map(|_| {
            let a = Ulid::new().to_string();
            SecretValue::new(format!("sk-{prefix}-{}{}", &a[..26], &a[..6]))
        })
        .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn cached_key_survives_an_attack_on_its_prefix() {
    bounded(async {
        let fx = fixture("auth_prefix_attack").await;
        let issued = fx.issue("k-1").await;
        let run = start(&fx, "auth_prefix_attack", AuthConfig::default()).await;
        run.auth(&issued.secret).await.unwrap();
        let prefix = issued.secret.expose()[3..11].to_owned();

        for (n, key) in same_prefix_failures(&prefix, 21).iter().enumerate() {
            let r = run
                .auth
                .authenticate_key(
                    &Credentials::Bearer(key.clone()),
                    ip(100 + u8::try_from(n).unwrap()),
                )
                .await;
            if n < 20 {
                assert_eq!(r, Err(AuthError::Unauthenticated), "failure {n}");
            } else {
                assert!(matches!(r, Err(AuthError::Throttled { .. })), "{r:?}");
            }
        }
        assert_eq!(run.lookups(), 21, "the 21st was refused before PostgreSQL");
        // The cached key with that prefix keeps working from a fresh source.
        let p = run
            .auth
            .authenticate_key(&Credentials::Bearer(issued.secret.clone()), ip(200))
            .await
            .unwrap();
        assert_eq!(p.key, Some(issued.key));
        assert_eq!(run.lookups(), 21);
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn failures_are_throttled_locally_while_redis_is_down() {
    bounded(async {
        let fx = fixture("auth_redis_down").await;
        let run = start_with(&fx, "auth_redis_down", AuthConfig::default(), true).await;
        for n in 1..=20 {
            assert_eq!(
                run.auth(&random_key()).await,
                Err(AuthError::Unauthenticated),
                "failure {n}"
            );
        }
        assert!(matches!(
            run.auth(&random_key()).await,
            Err(AuthError::Throttled { .. })
        ));
        assert_eq!(run.lookups(), 20);
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrent_bootstraps_conflict() {
    bounded(async {
        let fx = fixture("auth_bootstrap_race").await;
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(fx.h.db.url()),
            read_replica_url: None,
            sizes: PoolSizes {
                admin: 8,
                ..test_pool_sizes()
            },
            acquire_timeout: Duration::from_secs(10),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-auth-bootstrap".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let repo = PgPrincipalRepo::new(&pools);
        let attempts = (0..8).map(|_| {
            let repo = repo.clone();
            tokio::spawn(async move {
                let audit = AuditEntry {
                    id: EventId::new(Ulid::new()),
                    actor_kind: AuditActorKind::MasterKey,
                    actor_id: "master_key".to_owned(),
                };
                repo.bootstrap(
                    &audit,
                    UserId::new(Ulid::new()),
                    "admin@example.com",
                    PASSWORD_HASH,
                    OrgId::new(Ulid::new()),
                    litellm_domain::ids::TeamId::new(Ulid::new()),
                )
                .await
            })
        });
        let mut outcomes = Vec::new();
        for attempt in futures_util::future::join_all(attempts).await {
            outcomes.push(attempt.unwrap());
        }
        assert_eq!(
            outcomes.iter().filter(|o| o.is_ok()).count(),
            1,
            "{outcomes:?}"
        );
        assert!(
            outcomes
                .iter()
                .filter(|o| o.is_err())
                .all(|o| *o == Err(AuthRepoError::Conflict)),
            "{outcomes:?}"
        );
        pools.close().await.unwrap();
    })
    .await;
}

#[test]
fn the_local_failure_counters_are_bounded_and_fail_closed() {
    use litellm_app::auth::{FailureThrottle, LOCAL_SCOPES_CAP};
    use litellm_domain::ratelimit::LimitCheck;
    use litellm_ports::limits::AuthFailureScope;

    let throttle = FailureThrottle::new(Duration::from_secs(60));
    let source = |n: usize| {
        AuthFailureScope::Ip(IpAddr::V4(std::net::Ipv4Addr::from(
            u32::try_from(n).unwrap() + 1,
        )))
    };
    for n in 0..LOCAL_SCOPES_CAP {
        assert_eq!(
            throttle.hit_local(source(n), 5),
            LimitCheck::Admit,
            "scope {n}"
        );
    }
    assert!(
        matches!(
            throttle.hit_local(source(LOCAL_SCOPES_CAP), 5),
            LimitCheck::Rejected { retry_after_ms: Some(ms) } if ms > 0
        ),
        "a new scope past the cap is refused"
    );
    assert_eq!(
        throttle.hit_local(source(0), 5),
        LimitCheck::Admit,
        "a tracked scope keeps counting"
    );
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| (*name).to_owned()).collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn search_tool_layers_of_key_team_and_user_intersect() {
    bounded(async {
        let fx = fixture("auth_search_layers").await;
        let issued = fx.issue("k-1").await;
        sqlx::query!(
            "UPDATE api_keys SET allowed_search_tools = $2 WHERE id = $1",
            to_uuid(issued.key.ulid()),
            &names(&["web", "news"])
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE teams SET allowed_search_tools = $2 WHERE id = $1",
            to_uuid(fx.team.ulid()),
            &names(&["web", "news", "images"])
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE users SET allowed_search_tools = $2 WHERE id = $1",
            to_uuid(fx.owner.ulid()),
            &names(&["web", "images"])
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let run = start(&fx, "auth_search_layers", AuthConfig::default()).await;
        let p = run.auth(&issued.secret).await.unwrap();
        assert!(p.search_tools.permits("web"));
        assert!(
            !p.search_tools.permits("news"),
            "the user layer does not list it"
        );
        assert!(
            !p.search_tools.permits("images"),
            "the key layer does not list it"
        );
        assert!(!p.search_tools.permits("unlisted"));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn deny_by_default_needs_every_layer_to_list_the_search_tool() {
    bounded(async {
        let fx = fixture("auth_search_deny").await;
        let issued = fx.issue("k-1").await;
        sqlx::query!(
            "UPDATE organizations SET search_tool_deny_by_default = true WHERE id = $1",
            to_uuid(fx.org.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE api_keys SET allowed_search_tools = $2 WHERE id = $1",
            to_uuid(issued.key.ulid()),
            &names(&["web"])
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE teams SET allowed_search_tools = $2 WHERE id = $1",
            to_uuid(fx.team.ulid()),
            &names(&["web"])
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let run = start(&fx, "auth_search_deny", AuthConfig::default()).await;
        let p = run.auth(&issued.secret).await.unwrap();
        assert!(
            !p.search_tools.permits("web"),
            "the user layer lists nothing"
        );
        run.stop().await;

        sqlx::query!(
            "UPDATE users SET allowed_search_tools = $2 WHERE id = $1",
            to_uuid(fx.owner.ulid()),
            &names(&["web"])
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let run = start(&fx, "auth_search_deny_listed", AuthConfig::default()).await;
        let p = run.auth(&issued.secret).await.unwrap();
        assert!(p.search_tools.permits("web"));
        assert!(!p.search_tools.permits("news"));
        run.stop().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn key_cache_control_list_reaches_the_principal_and_an_empty_list_allows_none() {
    bounded(async {
        let fx = fixture("auth_cache_controls").await;
        let unlisted = fx.issue("k-none").await;
        let listed = fx.issue("k-list").await;
        let empty = fx.issue("k-empty").await;
        for (issued, list) in [
            (&listed, Some(names(&["no-cache", "ttl"]))),
            (&empty, Some(Vec::new())),
        ] {
            sqlx::query!(
                "UPDATE api_keys SET allowed_cache_controls = $2 WHERE id = $1",
                to_uuid(issued.key.ulid()),
                list.as_deref()
            )
            .execute(&fx.h.pool)
            .await
            .unwrap();
        }
        let run = start(&fx, "auth_cache_controls", AuthConfig::default()).await;
        assert_eq!(
            run.auth(&unlisted.secret)
                .await
                .unwrap()
                .key_admission
                .cache_controls,
            None
        );
        assert_eq!(
            run.auth(&listed.secret)
                .await
                .unwrap()
                .key_admission
                .cache_controls,
            Some(["no-cache".to_owned(), "ttl".to_owned()].into())
        );
        assert_eq!(
            run.auth(&empty.secret)
                .await
                .unwrap()
                .key_admission
                .cache_controls,
            Some(std::collections::BTreeSet::new()),
            "a stored empty list allows no cache control"
        );
        run.stop().await;
    })
    .await;
}
