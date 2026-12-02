//! Key use cases and idempotency (plan Task 16; design §6.1, §8.11, §8.11.3; D18, D27, D28;
//! Review Focus 5; ruling C2 lock order).

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::join_all;
use jiff::{SignedDuration, Timestamp};
use litellm_app::admin::keys::{KeyRequest, KeyStores, Keys, OwnerRef};
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::license::{Gate, GateCounters, LicenseHandle};
use litellm_app::{OsSecretRng, UlidGen};
use litellm_domain::authz::{Caller, KeyScope, Role, RoleScope, Subject, membership_coverage};
use litellm_domain::ids::{
    ApiKeyId, EventId, InstanceId, MembershipId, OrgId, ProjectId, ServiceAccountId, TeamId, UserId,
};
use litellm_domain::keys::{RotationPolicy, parse_key};
use litellm_domain::limits::{Budget, BudgetPeriod, LimitPolicy};
use litellm_domain::money::Money;
use litellm_domain::state::api_key::ApiKeyEvent;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::keys::PgKeyRepo;
use litellm_infra_postgres::license::PgLicenseRepo;
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_ports::clock::Clock;
use litellm_ports::jobs::{JobError, JobLock, JobName, LeaderLease};
use litellm_ports::keys::{Issued, KeyError, KeyRepo};
use litellm_ports::tenancy::{
    Actor, CascadeMode, LimitTarget, NewMembership, NewProject, NewServiceAccount, TenancyError,
};
use litellm_test_suite::pg::test_pool_sizes;
use litellm_test_suite::tenant::{fixture_key_hash, fixture_key_prefix};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::json;
use sha2::{Digest, Sha256};
use sqlx::PgPool;
use tracing_subscriber::fmt::format::FmtSpan;
use ulid::Ulid;

use super::tenancy::{Harness, at, harness, session};
use crate::support::{LogBuf, bounded, wait_for_lock_waiters};

const LIFECYCLE_JOB: JobName = JobName("key_lifecycle");

/// Business time the tests move by hand (`Clock` is a replaceable seam, §11), whole
/// microseconds like `timestamptz`.
#[derive(Clone)]
pub(crate) struct TestClock(Arc<Mutex<Timestamp>>);

impl TestClock {
    pub(super) fn new() -> TestClock {
        let now = Timestamp::from_microsecond(Timestamp::now().as_microsecond()).unwrap();
        TestClock(Arc::new(Mutex::new(now)))
    }

    pub(super) fn advance(&self, by: SignedDuration) {
        let mut now = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *now = now.checked_add(by).unwrap();
    }
}

impl Clock for TestClock {
    fn now(&self) -> Timestamp {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub(super) type TestKeys = Keys<
    PgKeyRepo,
    PgIdempotencyRepo,
    PgTenancyRepo,
    OsSecretRng,
    TestClock,
    UlidGen,
    PgLicenseRepo,
>;

pub(super) fn keys_over(pools: &PgPools, clock: &TestClock) -> TestKeys {
    Keys::new(
        KeyStores {
            repo: PgKeyRepo::new(pools),
            idempotency: PgIdempotencyRepo::new(pools),
            tenancy: PgTenancyRepo::new(pools),
        },
        OsSecretRng,
        clock.clone(),
        UlidGen,
        RotationPolicy::default(),
        Gate::new(
            LicenseHandle::new().0,
            PgLicenseRepo::new(pools, Arc::new(UlidGen)),
            UlidGen,
            Arc::new(GateCounters::default()),
        ),
    )
}

pub(super) struct Fx {
    pub(super) h: Harness,
    pub(super) clock: TestClock,
    pub(super) keys: TestKeys,
    pub(super) repo: PgKeyRepo,
    pub(super) org: OrgId,
    pub(super) team: TeamId,
    /// A `member` of the team, owner of most test keys.
    pub(super) owner: UserId,
    pub(super) member: Actor,
    /// The team's `team_admin`.
    pub(super) admin: Actor,
}

pub(super) async fn fixture(case: &str) -> Fx {
    let h = harness(case).await;
    let org = h.org("acme").await;
    let team = h.team(org, "core").await;
    let owner = h.user("dev@example.test", None).await;
    let member = h.member(owner, org, Some(team), Role::Member).await;
    let lead = h.user("lead@example.test", None).await;
    let admin = h.member(lead, org, Some(team), Role::TeamAdmin).await;
    let clock = TestClock::new();
    let keys = keys_over(&h.pools, &clock);
    let repo = PgKeyRepo::new(&h.pools);
    Fx {
        h,
        clock,
        keys,
        repo,
        org,
        team,
        owner,
        member,
        admin,
    }
}

pub(super) fn request(team: TeamId, owner: OwnerRef) -> KeyRequest {
    KeyRequest {
        team,
        project: None,
        owner,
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
    }
}

pub(super) fn body(name: &str) -> serde_json::Value {
    json!({ "name": name, "scopes": ["inference"] })
}

/// An actor authenticated by an API key with its owner's (or bound) role at `team`.
fn key_actor(
    key: ApiKeyId,
    owner: Option<UserId>,
    scopes: &[KeyScope],
    team: TeamId,
    role: Role,
) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Key {
                key,
                owner_user: owner,
                scopes: scopes.iter().copied().collect(),
            },
            grants: at(role, RoleScope::Team(team)),
        },
        audit_id: key.to_string(),
    }
}

/// The part after the prefix: the bytes that must never be stored or logged.
pub(super) fn secret32(issued: &Issued) -> String {
    let (_, secret) = issued.secret.expose().rsplit_once('-').unwrap();
    assert_eq!(secret.len(), 32);
    secret.to_owned()
}

/// Rows of the four tables an issue writes whose text form contains `needle`.
pub(super) async fn plaintext_rows(pool: &PgPool, needle: &str) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT (SELECT count(*) FROM api_keys t WHERE t::text LIKE '%' || $1 || '%')
                + (SELECT count(*) FROM idempotency_keys t WHERE t::text LIKE '%' || $1 || '%')
                + (SELECT count(*) FROM audit_log t WHERE t::text LIKE '%' || $1 || '%')
                + (SELECT count(*) FROM event_outbox t WHERE t::text LIKE '%' || $1 || '%')
                AS "n!""#,
        needle
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

async fn state_of(pool: &PgPool, key: ApiKeyId) -> String {
    sqlx::query_scalar!(
        "SELECT state FROM api_keys WHERE id = $1",
        to_uuid(key.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

async fn grace_us(pool: &PgPool, key: ApiKeyId) -> Option<i64> {
    sqlx::query_scalar!(
        r#"SELECT (extract(epoch from grace_until) * 1000000)::bigint AS "us"
             FROM api_keys WHERE id = $1"#,
        to_uuid(key.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

async fn idempotency_rows(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM idempotency_keys"#)
        .fetch_one(pool)
        .await
        .unwrap()
}

/// `key_lifecycle` events about `key` with event name `event`.
async fn lifecycle_events(pool: &PgPool, key: ApiKeyId, event: &str) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM event_outbox
            WHERE kind = 'key_lifecycle' AND metadata->>'key_id' = $1
              AND metadata->>'event' = $2"#,
        key.to_string(),
        event
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

/// Key use cases over their own pools (`admin` connections), optionally with sessions that give
/// up a lock wait after 300 ms.
async fn own_pools(fx: &Fx, admin: u32, lock_timeout: bool) -> PgPools {
    let url = fx.h.db.url();
    let sep = if url.contains('?') { '&' } else { '?' };
    let url = if lock_timeout {
        format!("{url}{sep}options=-c%20lock_timeout%3D300ms")
    } else {
        url
    };
    let cfg = PoolsConfig {
        url: SecretValue::new(url),
        read_replica_url: None,
        sizes: PoolSizes {
            admin,
            ..test_pool_sizes()
        },
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-keys".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    PgPools::connect(&cfg).await.unwrap()
}

impl Fx {
    fn user_key(&self, owner: UserId) -> KeyRequest {
        request(self.team, OwnerRef::User(owner))
    }

    /// A key of the fixture's member, issued by the member.
    pub(super) async fn issue(&self, idem: &str) -> Issued {
        self.keys
            .create(&self.member, self.user_key(self.owner), idem, &body(idem))
            .await
            .unwrap()
    }

    pub(super) async fn lease(&self) -> (PgJobLock, LeaderLease) {
        let lock = PgJobLock::connect(
            &SecretValue::new(self.h.db.url()),
            InstanceId::new(Ulid::new()),
            &self.h.pools,
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        let lease = lock.try_acquire(LIFECYCLE_JOB).await.unwrap().unwrap();
        (lock, lease)
    }

    /// A pending claim of `predecessor` that expires `window` after now.
    async fn pending_for(
        &self,
        lease: &LeaderLease,
        predecessor: ApiKeyId,
        window: SignedDuration,
    ) -> ApiKeyId {
        let id = ApiKeyId::new(Ulid::new());
        let now = self.clock.now();
        let created = self
            .repo
            .create_pending(
                EventId::new(Ulid::new()),
                predecessor,
                id,
                now.checked_add(window).unwrap(),
                lease,
                now,
            )
            .await
            .unwrap();
        assert!(created);
        id
    }

    pub(super) async fn pending(&self, lease: &LeaderLease, predecessor: ApiKeyId) -> ApiKeyId {
        self.pending_for(lease, predecessor, RotationPolicy::default().claim_window)
            .await
    }
}

#[tokio::test]
async fn create_returns_plaintext_once_and_persists_only_hash() {
    bounded(async {
        let logs = LogBuf::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(logs.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::TRACE)
            .with_span_events(FmtSpan::FULL)
            .finish();
        let _guard = litellm_test_suite::spans::set_thread_default(subscriber);

        let fx = fixture("keys_create_once").await;
        let revision = fx.h.revision(fx.org).await;
        let issued = fx.issue("create-1").await;
        let text = issued.secret.expose().to_owned();
        let parsed = parse_key(&text).unwrap();
        let secret = secret32(&issued);

        let row = sqlx::query!(
            "SELECT state, key_hash, key_prefix, issued_at IS NOT NULL AS \"issued!\",
                    owner_user_id, scopes
               FROM api_keys WHERE id = $1",
            to_uuid(issued.key.ulid())
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(row.state, "active");
        assert!(row.issued);
        assert_eq!(
            row.key_hash.unwrap(),
            Sha256::digest(text.as_bytes()).to_vec()
        );
        assert_eq!(row.key_prefix.as_deref(), Some(&text[3..11]));
        assert_eq!(parsed.prefix.to_string(), &text[3..11]);
        assert_eq!(row.owner_user_id, Some(to_uuid(fx.owner.ulid())));
        assert_eq!(row.scopes, vec!["inference".to_owned()]);

        let idem = sqlx::query!(
            "SELECT principal_id, completed, resource_id, COALESCE(response->'body' = 'null'::jsonb, true) AS \"empty!\"
               FROM idempotency_keys"
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(idem.principal_id, format!("user:{}", fx.owner));
        assert!(idem.completed);
        assert_eq!(idem.resource_id, Some(issued.key.to_string()));
        assert!(idem.empty, "the record keeps the status only: the plaintext key is in no stored body");

        let kinds = sqlx::query_scalar!(
            "SELECT kind FROM event_outbox
              WHERE metadata->>'key_id' = $1 OR metadata->>'target_id' = $1
              ORDER BY created_seq",
            issued.key.to_string()
        )
        .fetch_all(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(kinds, ["key_lifecycle", "admin_audit"]);
        assert_eq!(lifecycle_events(&fx.h.pool, issued.key, "create").await, 1);
        assert_eq!(fx.h.revision(fx.org).await, revision + 1);

        for needle in [secret.as_str(), text.as_str()] {
            assert_eq!(plaintext_rows(&fx.h.pool, needle).await, 0, "stored");
        }
        assert!(!format!("{issued:?}").contains(&secret));
        let logged = logs.text();
        assert!(logged.contains("key_issued"), "capture saw nothing");
        assert!(logged.contains(&text[3..11]), "the prefix is loggable");
        assert!(!logged.contains(&secret), "the secret was logged");
    })
    .await;
}

#[tokio::test]
async fn same_idempotency_key_different_request_is_422() {
    bounded(async {
        let fx = fixture("keys_idem_mismatch").await;
        let req = fx.user_key(fx.owner);
        let first = fx
            .keys
            .create(&fx.member, req.clone(), "idem-1", &body("a"))
            .await
            .unwrap();
        let other = fx
            .keys
            .create(&fx.member, req.clone(), "idem-1", &body("b"))
            .await;
        assert_eq!(other, Err(KeyError::IdempotencyMismatch));
        // Secret members are not part of the digest; member order is not either.
        let same = json!({ "scopes": ["inference"], "key": "sk-chosen", "name": "a" });
        let again = fx.keys.create(&fx.member, req, "idem-1", &same).await;
        assert_eq!(again, Err(KeyError::SecretAlreadyIssued { key: first.key }));
        let keys = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM api_keys"#)
            .fetch_one(&fx.h.pool)
            .await
            .unwrap();
        assert_eq!(keys, 1);
    })
    .await;
}

#[tokio::test]
async fn retry_after_success_is_409_with_key_id() {
    bounded(async {
        let fx = fixture("keys_retry_409").await;
        let first = fx.issue("idem-r").await;
        let retry = fx
            .keys
            .create(&fx.member, fx.user_key(fx.owner), "idem-r", &body("idem-r"))
            .await;
        assert_eq!(retry, Err(KeyError::SecretAlreadyIssued { key: first.key }));
        let hashes = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM api_keys WHERE key_hash IS NOT NULL"#
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(hashes, 1);
        assert_eq!(idempotency_rows(&fx.h.pool).await, 1);
    })
    .await;
}

#[tokio::test]
async fn rolled_back_issue_can_retry_with_same_key() {
    bounded(async {
        let fx = fixture("keys_rollback_retry").await;
        let pools = own_pools(&fx, 1, true).await;
        let keys = keys_over(&pools, &fx.clock);

        // A concurrent transaction holds the team row; the issue gives up after 300 ms.
        let mut blocker = fx.h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM teams WHERE id = $1 FOR UPDATE",
            to_uuid(fx.team.ulid())
        )
        .fetch_one(&mut *blocker)
        .await
        .unwrap();
        let req = fx.user_key(fx.owner);
        match keys
            .create(&fx.member, req.clone(), "idem-rb", &body("rb"))
            .await
        {
            Err(KeyError::Persistence(msg)) => assert!(msg.contains("lock timeout"), "{msg}"),
            other => panic!("expected the lock timeout to abort the issue, got {other:?}"),
        }
        blocker.rollback().await.unwrap();
        assert_eq!(idempotency_rows(&fx.h.pool).await, 0);

        let issued = keys
            .create(&fx.member, req, "idem-rb", &body("rb"))
            .await
            .unwrap();
        assert_eq!(state_of(&fx.h.pool, issued.key).await, "active");
        assert_eq!(idempotency_rows(&fx.h.pool).await, 1);
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn rotate_requires_active_and_revokes_existing_pending() {
    bounded(async {
        let fx = fixture("keys_rotate").await;
        let k = fx.issue("c1").await;
        let (lock, lease) = fx.lease().await;
        let pending = fx.pending(&lease, k.key).await;
        lock.close().await;

        let next = fx
            .keys
            .rotate(&fx.member, k.key, "r1", &json!({}))
            .await
            .unwrap();
        assert_eq!(state_of(&fx.h.pool, pending).await, "revoked");
        assert_eq!(state_of(&fx.h.pool, k.key).await, "rotating");
        let grace = fx
            .clock
            .now()
            .checked_add(SignedDuration::from_hours(24))
            .unwrap();
        assert_eq!(
            grace_us(&fx.h.pool, k.key).await,
            Some(grace.as_microsecond())
        );
        let succ = sqlx::query!(
            "SELECT state, predecessor_key_id, key_hash FROM api_keys WHERE id = $1",
            to_uuid(next.key.ulid())
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(succ.state, "active");
        assert_eq!(succ.predecessor_key_id, Some(to_uuid(k.key.ulid())));
        assert_eq!(
            succ.key_hash.unwrap(),
            Sha256::digest(next.secret.expose().as_bytes()).to_vec()
        );
        let revoked = sqlx::query_scalar!(
            r#"SELECT metadata->'revoked_key_ids' AS "ids!" FROM event_outbox
                WHERE kind = 'key_lifecycle' AND metadata->>'event' = 'rotate'"#
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(revoked, json!([pending.to_string()]));

        let again = fx.keys.rotate(&fx.member, k.key, "r2", &json!({})).await;
        assert!(
            matches!(again, Err(KeyError::InvalidTransition(_))),
            "{again:?}"
        );
        let retry = fx.keys.rotate(&fx.member, k.key, "r1", &json!({})).await;
        assert_eq!(retry, Err(KeyError::SecretAlreadyIssued { key: next.key }));
        for secret in [secret32(&k), secret32(&next)] {
            assert_eq!(plaintext_rows(&fx.h.pool, &secret).await, 0);
        }
    })
    .await;
}

#[tokio::test]
async fn rotation_successor_keeps_owner_and_bound_role() {
    bounded(async {
        let fx = fixture("keys_successor_owner").await;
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
        let sa_key = fx
            .keys
            .create(
                &fx.admin,
                request(fx.team, OwnerRef::ServiceAccount(sa)),
                "sa-1",
                &body("sa"),
            )
            .await
            .unwrap();
        let user_key = fx.issue("u-1").await;
        let (lock, lease) = fx.lease().await;
        let sa_pending = fx.pending(&lease, sa_key.key).await;
        lock.close().await;
        let sa_next = fx
            .keys
            .rotate(&fx.admin, sa_key.key, "sa-r", &json!({}))
            .await
            .unwrap();
        let user_next = fx
            .keys
            .rotate(&fx.admin, user_key.key, "u-r", &json!({}))
            .await
            .unwrap();

        let owners = |id: ApiKeyId| {
            let pool = fx.h.pool.clone();
            async move {
                let r = sqlx::query!(
                    "SELECT owner_user_id, owner_service_account_id, bound_role, scopes
                       FROM api_keys WHERE id = $1",
                    to_uuid(id.ulid())
                )
                .fetch_one(&pool)
                .await
                .unwrap();
                (
                    r.owner_user_id,
                    r.owner_service_account_id,
                    r.bound_role,
                    r.scopes,
                )
            }
        };
        let sa_owner = (
            None,
            Some(to_uuid(sa.ulid())),
            Some("member".to_owned()),
            vec!["inference".to_owned(), "key:claim_self".to_owned()],
        );
        for id in [sa_key.key, sa_pending, sa_next.key] {
            assert_eq!(owners(id).await, sa_owner, "{id}");
        }
        let user_owner = (
            Some(to_uuid(fx.owner.ulid())),
            None,
            None,
            vec!["inference".to_owned()],
        );
        for id in [user_key.key, user_next.key] {
            assert_eq!(owners(id).await, user_owner, "{id}");
        }
    })
    .await;
}

#[tokio::test]
async fn pending_claim_survives_restart_and_has_no_secret() {
    bounded(async {
        let fx = fixture("keys_pending_restart").await;
        let k = fx.issue("c1").await;
        let (lock, lease) = fx.lease().await;
        let pending = fx.pending(&lease, k.key).await;
        // A retried job run creates nothing more (one pending claim per predecessor).
        let retried = fx
            .repo
            .create_pending(
                EventId::new(Ulid::new()),
                k.key,
                ApiKeyId::new(Ulid::new()),
                fx.clock
                    .now()
                    .checked_add(SignedDuration::from_hours(1))
                    .unwrap(),
                &lease,
                fx.clock.now(),
            )
            .await
            .unwrap();
        assert!(!retried);
        lock.close().await;
        let row = sqlx::query!(
            "SELECT state, issued_at IS NULL AS \"no_issued!\", key_hash, key_prefix,
                    predecessor_key_id, owner_user_id
               FROM api_keys WHERE predecessor_key_id = $1",
            to_uuid(k.key.ulid())
        )
        .fetch_all(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(row.len(), 1);
        let row = &row[0];
        assert_eq!(row.state, "pending_claim");
        assert!(row.no_issued);
        assert_eq!(row.key_hash, None);
        assert_eq!(row.key_prefix, None);
        assert_eq!(row.owner_user_id, Some(to_uuid(fx.owner.ulid())));
        assert_eq!(
            lifecycle_events(&fx.h.pool, pending, "rotation_pending").await,
            1
        );

        // Restart: every application object and pool goes away; nothing of the claim was in
        // memory, so a new process claims it.
        let Fx {
            h,
            clock,
            keys,
            repo,
            admin,
            ..
        } = fx;
        drop(keys);
        drop(repo);
        h.pools.close().await.unwrap();
        let cfg = PoolsConfig {
            url: SecretValue::new(h.db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-keys-restarted".to_owned(),
            close_timeout: Duration::from_secs(30),
        };
        let pools = PgPools::connect(&cfg).await.unwrap();
        let keys = keys_over(&pools, &clock);
        let issued = keys
            .claim(&admin, pending, "claim-1", &json!({}))
            .await
            .unwrap();
        assert_eq!(issued.key, pending);
        assert_eq!(state_of(&h.pool, pending).await, "active");
        assert_eq!(state_of(&h.pool, k.key).await, "rotating");
        let hash = sqlx::query_scalar!(
            "SELECT key_hash FROM api_keys WHERE id = $1",
            to_uuid(pending.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(
            hash.unwrap(),
            Sha256::digest(issued.secret.expose().as_bytes()).to_vec()
        );
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn claim_is_issued_at_most_once_and_never_persists_plaintext() {
    bounded(async {
        let fx = fixture("keys_claim_once").await;
        let k = fx.issue("c1").await;
        let (lock, lease) = fx.lease().await;
        let pending = fx.pending(&lease, k.key).await;
        lock.close().await;

        let pools = own_pools(&fx, 8, false).await;
        let keys = keys_over(&pools, &fx.clock);
        let keys = &keys;
        let admin = &fx.admin;
        let attempts = (0..8).map(|i| async move {
            let idem = if i < 4 {
                "same".to_owned()
            } else {
                format!("other-{i}")
            };
            keys.claim(admin, pending, &idem, &json!({})).await
        });
        let results = join_all(attempts).await;
        let issued: Vec<&Issued> = results.iter().filter_map(|r| r.as_ref().ok()).collect();
        assert_eq!(issued.len(), 1, "{results:?}");
        assert_eq!(issued[0].key, pending);
        for r in &results {
            match r {
                Ok(_) => {}
                Err(KeyError::SecretAlreadyIssued { key }) => assert_eq!(*key, pending),
                Err(KeyError::InvalidTransition(_)) => {}
                Err(other) => panic!("unexpected claim outcome {other:?}"),
            }
        }
        assert_eq!(lifecycle_events(&fx.h.pool, pending, "claim").await, 1);
        let secret = secret32(issued[0]);
        assert_eq!(plaintext_rows(&fx.h.pool, &secret).await, 0);
        assert_eq!(
            plaintext_rows(&fx.h.pool, issued[0].secret.expose()).await,
            0
        );
        pools.close().await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn claim_rechecks_owner_and_expiry() {
    bounded(async {
        let fx = fixture("keys_claim_rechecks").await;
        let k1 = fx.issue("c1").await;
        let other = fx.h.user("ops@example.test", None).await;
        let other_member =
            fx.h.member(other, fx.org, Some(fx.team), Role::Member)
                .await;
        let k2 = fx
            .keys
            .create(&other_member, fx.user_key(other), "c2", &body("c2"))
            .await
            .unwrap();
        let (lock, lease) = fx.lease().await;
        let p1 = fx.pending(&lease, k1.key).await;
        let p2 = fx
            .pending_for(&lease, k2.key, SignedDuration::from_hours(1))
            .await;
        lock.close().await;
        let records = idempotency_rows(&fx.h.pool).await;

        fx.h.tenancy
            .disable_user(&fx.h.root, fx.owner)
            .await
            .unwrap();
        let disabled = fx.keys.claim(&fx.admin, p1, "claim-1", &json!({})).await;
        assert_eq!(disabled, Err(KeyError::OwnerUnavailable));

        fx.clock.advance(SignedDuration::from_hours(2));
        let late = fx.keys.claim(&fx.admin, p2, "claim-2", &json!({})).await;
        assert_eq!(late, Err(KeyError::ClaimExpired));
        assert_eq!(state_of(&fx.h.pool, k2.key).await, "active");
        assert_eq!(grace_us(&fx.h.pool, k2.key).await, None);
        assert_eq!(state_of(&fx.h.pool, p2).await, "pending_claim");
        assert_eq!(idempotency_rows(&fx.h.pool).await, records);
    })
    .await;
}

#[tokio::test]
async fn service_account_predecessor_claims_only_itself() {
    bounded(async {
        let fx = fixture("keys_sa_claim_self").await;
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
        let sa_req = request(fx.team, OwnerRef::ServiceAccount(sa));
        let k1 = fx
            .keys
            .create(&fx.admin, sa_req.clone(), "s1", &body("s1"))
            .await
            .unwrap();
        let k2 = fx
            .keys
            .create(&fx.admin, sa_req.clone(), "s2", &body("s2"))
            .await
            .unwrap();
        let (lock, lease) = fx.lease().await;
        let p1 = fx.pending(&lease, k1.key).await;
        let p2 = fx.pending(&lease, k2.key).await;
        lock.close().await;

        // The key authenticates with the scopes stored on it and the ServiceAccount's role.
        let bot = key_actor(
            k1.key,
            None,
            &[KeyScope::Inference, KeyScope::KeyClaimSelf],
            fx.team,
            Role::Member,
        );
        let mine = fx.keys.claim(&bot, p1, "b1", &json!({})).await.unwrap();
        assert_eq!(mine.key, p1);
        assert_eq!(state_of(&fx.h.pool, p1).await, "active");

        let theirs = fx.keys.claim(&bot, p2, "b2", &json!({})).await;
        assert_eq!(theirs, Err(KeyError::Forbidden));
        let rotate = fx.keys.rotate(&bot, k2.key, "b3", &json!({})).await;
        assert_eq!(rotate, Err(KeyError::Forbidden));
        let create = fx.keys.create(&bot, sa_req, "b4", &body("b4")).await;
        assert_eq!(create, Err(KeyError::Forbidden));
        assert_eq!(fx.keys.revoke(&bot, k2.key).await, Err(KeyError::Forbidden));
        assert_eq!(state_of(&fx.h.pool, p2).await, "pending_claim");
        assert_eq!(state_of(&fx.h.pool, k2.key).await, "active");
    })
    .await;
}

#[tokio::test]
async fn lost_response_recovery_by_revoke_and_reissue() {
    bounded(async {
        let fx = fixture("keys_lost_response").await;
        let mut req = fx.user_key(fx.owner);
        req.scopes = BTreeSet::from([KeyScope::Inference, KeyScope::AdminWrite]);
        let k = fx
            .keys
            .create(&fx.member, req, "l1", &body("l1"))
            .await
            .unwrap();
        let (lock, lease) = fx.lease().await;
        let pending = fx.pending(&lease, k.key).await;
        lock.close().await;
        let lost = fx
            .keys
            .claim(&fx.admin, pending, "l2", &json!({}))
            .await
            .unwrap();
        drop(lost);
        let grace = grace_us(&fx.h.pool, k.key).await;
        assert!(grace.is_some());

        // The old key, still in its grace period, revokes the successor nobody received.
        let old = key_actor(
            k.key,
            Some(fx.owner),
            &[KeyScope::Inference, KeyScope::AdminWrite],
            fx.team,
            Role::Member,
        );
        fx.keys.revoke(&old, pending).await.unwrap();
        assert_eq!(state_of(&fx.h.pool, pending).await, "revoked");
        let rotate = fx.keys.rotate(&old, k.key, "l3", &json!({})).await;
        assert!(
            matches!(rotate, Err(KeyError::InvalidTransition(_))),
            "{rotate:?}"
        );
        let fresh = fx
            .keys
            .create(&fx.admin, fx.user_key(fx.owner), "l4", &body("l4"))
            .await
            .unwrap();
        assert_eq!(state_of(&fx.h.pool, fresh.key).await, "active");
        assert_eq!(state_of(&fx.h.pool, k.key).await, "rotating");
        assert_eq!(grace_us(&fx.h.pool, k.key).await, grace);
    })
    .await;
}

#[tokio::test]
async fn active_record_cannot_be_claimed_again_after_idempotency_expiry() {
    bounded(async {
        let fx = fixture("keys_reclaim").await;
        let k = fx.issue("c1").await;
        let (lock, lease) = fx.lease().await;
        let pending = fx.pending(&lease, k.key).await;
        lock.close().await;
        fx.keys
            .claim(&fx.admin, pending, "x", &json!({}))
            .await
            .unwrap();

        // Expired but not yet cleaned up: the record no longer answers, the state does.
        sqlx::query!(
            "UPDATE idempotency_keys SET expires_at = now() - interval '1 second' WHERE key = 'x'"
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let expired = fx.keys.claim(&fx.admin, pending, "x", &json!({})).await;
        assert!(
            matches!(expired, Err(KeyError::InvalidTransition(_))),
            "{expired:?}"
        );
        sqlx::query!("DELETE FROM idempotency_keys")
            .execute(&fx.h.pool)
            .await
            .unwrap();
        let deleted = fx.keys.claim(&fx.admin, pending, "x", &json!({})).await;
        assert!(
            matches!(deleted, Err(KeyError::InvalidTransition(_))),
            "{deleted:?}"
        );
        let hashes = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM event_outbox
                WHERE kind = 'key_lifecycle' AND metadata->>'event' = 'claim'"#
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(hashes, 1);
    })
    .await;
}

#[tokio::test]
async fn keys_authorize_before_revealing_and_respect_the_owner_ceiling() {
    bounded(async {
        let fx = fixture("keys_authorize_first").await;
        let missing = ApiKeyId::new(Ulid::new());
        assert_eq!(
            fx.keys.revoke(&fx.admin, missing).await,
            Err(KeyError::Forbidden)
        );
        assert_eq!(
            fx.keys.claim(&fx.admin, missing, "m", &json!({})).await,
            Err(KeyError::Forbidden)
        );
        assert_eq!(
            fx.keys.revoke(&fx.h.root, missing).await,
            Err(KeyError::NotFound)
        );

        // Another organization's key is as invisible as a missing one.
        let org2 = fx.h.org("globex").await;
        let team2 = fx.h.team(org2, "core").await;
        let stranger = fx.h.user("x@globex.test", None).await;
        fx.h.member(stranger, org2, Some(team2), Role::Member).await;
        let foreign = fx
            .keys
            .create(
                &fx.h.root,
                request(team2, OwnerRef::User(stranger)),
                "f1",
                &body("f1"),
            )
            .await
            .unwrap();
        assert_eq!(
            fx.keys.revoke(&fx.admin, foreign.key).await,
            Err(KeyError::Forbidden)
        );
        assert_eq!(
            fx.keys
                .rotate(&fx.admin, foreign.key, "f2", &json!({}))
                .await,
            Err(KeyError::Forbidden)
        );
        assert_eq!(state_of(&fx.h.pool, foreign.key).await, "active");

        // The issuer receives a secret that acts as the owner: a team admin cannot mint one for
        // the organization's admin, and a member only for themselves.
        let boss = fx.h.user("boss@example.test", None).await;
        fx.h.member(boss, fx.org, None, Role::OrgAdmin).await;
        assert_eq!(
            fx.keys
                .create(&fx.admin, fx.user_key(boss), "b1", &body("b1"))
                .await,
            Err(KeyError::Forbidden)
        );
        assert_eq!(
            fx.keys
                .create(&fx.member, fx.user_key(boss), "b2", &body("b2"))
                .await,
            Err(KeyError::Forbidden)
        );
        let boss_key = fx
            .keys
            .create(&fx.h.root, fx.user_key(boss), "b3", &body("b3"))
            .await
            .unwrap();
        assert_eq!(
            fx.keys
                .rotate(&fx.admin, boss_key.key, "b4", &json!({}))
                .await,
            Err(KeyError::Forbidden)
        );

        // A project of another team, and a claim-self scope on a user key, are refused.
        let project2 =
            fx.h.tenancy
                .create_project(
                    &fx.h.root,
                    NewProject {
                        team: team2,
                        name: "p".to_owned(),
                    },
                )
                .await
                .unwrap();
        let mut cross: KeyRequest = fx.user_key(fx.owner);
        cross.project = Some(project2);
        assert_eq!(
            fx.keys.create(&fx.admin, cross, "p1", &body("p1")).await,
            Err(KeyError::Forbidden)
        );
        let mut claim_self = fx.user_key(fx.owner);
        claim_self.scopes.insert(KeyScope::KeyClaimSelf);
        assert!(matches!(
            fx.keys
                .create(&fx.member, claim_self, "p2", &body("p2"))
                .await,
            Err(KeyError::Validation(_))
        ));
        assert_eq!(idempotency_rows(&fx.h.pool).await, 2);
    })
    .await;
}

#[tokio::test]
async fn revoke_block_unblock_follow_the_state_machine() {
    bounded(async {
        let fx = fixture("keys_state_changes").await;
        let k = fx.issue("c1").await;
        let revision = fx.h.revision(fx.org).await;
        let audit = fx.h.audit_rows().await;
        fx.keys.block(&fx.admin, k.key).await.unwrap();
        let blocked = sqlx::query!(
            "SELECT state, block_reasons FROM api_keys WHERE id = $1",
            to_uuid(k.key.ulid())
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            (blocked.state, blocked.block_reasons),
            ("blocked".to_owned(), vec!["admin".to_owned()])
        );
        fx.keys.unblock(&fx.admin, k.key).await.unwrap();
        assert_eq!(state_of(&fx.h.pool, k.key).await, "active");
        fx.keys.revoke(&fx.member, k.key).await.unwrap();
        assert_eq!(state_of(&fx.h.pool, k.key).await, "revoked");
        let again = fx.keys.revoke(&fx.member, k.key).await;
        assert!(
            matches!(again, Err(KeyError::InvalidTransition(_))),
            "{again:?}"
        );
        for event in ["block", "unblock", "revoke"] {
            assert_eq!(
                lifecycle_events(&fx.h.pool, k.key, event).await,
                1,
                "{event}"
            );
        }
        assert_eq!(fx.h.audit_rows().await, audit + 3);
        assert_eq!(fx.h.revision(fx.org).await, revision + 3);
    })
    .await;
}

#[tokio::test]
async fn lifecycle_transitions_apply_only_when_due() {
    bounded(async {
        let fx = fixture("keys_lifecycle_due").await;
        let k = fx.issue("c1").await;
        fx.keys
            .rotate(&fx.member, k.key, "r1", &json!({}))
            .await
            .unwrap();
        let (lock, lease) = fx.lease().await;
        let now = fx.clock.now();
        let early = fx
            .repo
            .apply_lifecycle(
                EventId::new(Ulid::new()),
                k.key,
                ApiKeyEvent::GraceElapsed,
                &lease,
                now,
            )
            .await;
        assert_eq!(early, Ok(false));
        assert_eq!(state_of(&fx.h.pool, k.key).await, "rotating");
        let later = now.checked_add(SignedDuration::from_hours(25)).unwrap();
        let due = fx
            .repo
            .apply_lifecycle(
                EventId::new(Ulid::new()),
                k.key,
                ApiKeyEvent::GraceElapsed,
                &lease,
                later,
            )
            .await;
        assert_eq!(due, Ok(true));
        assert_eq!(state_of(&fx.h.pool, k.key).await, "expired");
        assert_eq!(
            lifecycle_events(&fx.h.pool, k.key, "grace_elapsed").await,
            1
        );

        // A deposed leader writes nothing.
        lock.release(&lease).await.unwrap();
        let current = lock.try_acquire(LIFECYCLE_JOB).await.unwrap().unwrap();
        let stale = fx
            .repo
            .create_pending(
                EventId::new(Ulid::new()),
                k.key,
                ApiKeyId::new(Ulid::new()),
                later,
                &lease,
                later,
            )
            .await;
        assert!(
            matches!(stale, Err(KeyError::Fenced(JobError::Fenced { .. }))),
            "{stale:?}"
        );
        lock.release(&current).await.unwrap();
        lock.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn issuing_racing_a_team_deletion_never_leaves_a_live_key() {
    bounded(async {
        let fx = fixture("keys_race_team_delete").await;
        let pools = own_pools(&fx, 2, false).await;
        let keys = keys_over(&pools, &fx.clock);
        let tenancy = Tenancy::new(PgTenancyRepo::new(&pools), UlidGen, LicenseHandle::new().0);

        // Pin the interleaving: the issue holds the team `FOR KEY SHARE` and waits on the owner
        // row; the deletion then waits on the team; only then does the owner row come free.
        let mut blocker = fx.h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM users WHERE id = $1 FOR UPDATE",
            to_uuid(fx.owner.ulid())
        )
        .fetch_one(&mut *blocker)
        .await
        .unwrap();
        let race = body("race");
        let issue = keys.create(&fx.member, fx.user_key(fx.owner), "race", &race);
        let delete = async {
            wait_for_lock_waiters(&fx.h.pool, 1).await;
            tenancy
                .delete_team(&fx.h.root, fx.team, CascadeMode::Revoke)
                .await
        };
        let release = async {
            wait_for_lock_waiters(&fx.h.pool, 2).await;
            blocker.commit().await.unwrap();
        };
        let (issued, deleted, ()) = tokio::join!(issue, delete, release);
        let issued = issued.unwrap();
        let effects = deleted.unwrap();
        assert_eq!(effects.revoked_keys, 1);
        assert_eq!(state_of(&fx.h.pool, issued.key).await, "revoked");
        pools.close().await.unwrap();
    })
    .await;
}

/// A membership at `project` (with its team) for `user`, and the matching actor.
async fn project_member(fx: &Fx, user: UserId, project: ProjectId, role: Role) -> Actor {
    let m = NewMembership {
        user,
        org: fx.org,
        team: Some(fx.team),
        project: Some(project),
        role,
    };
    fx.h.tenancy.add_membership(&fx.h.root, m).await.unwrap();
    session(user, at(role, RoleScope::Project(project)))
}

#[tokio::test]
async fn owner_and_admins_who_may_issue_claim_pending_keys() {
    bounded(async {
        let fx = fixture("keys_claim_d27a").await;
        let other = fx.h.user("ops@example.test", None).await;
        let other_member =
            fx.h.member(other, fx.org, Some(fx.team), Role::Member)
                .await;
        let mine = fx.issue("m1").await;
        let theirs = fx
            .keys
            .create(&other_member, fx.user_key(other), "o1", &body("o1"))
            .await
            .unwrap();
        let boss = fx.h.user("boss@example.test", None).await;
        let org_admin = fx.h.member(boss, fx.org, None, Role::OrgAdmin).await;
        let boss_key = fx
            .keys
            .create(&fx.h.root, fx.user_key(boss), "b1", &body("b1"))
            .await
            .unwrap();
        let project =
            fx.h.tenancy
                .create_project(
                    &fx.h.root,
                    NewProject {
                        team: fx.team,
                        name: "p".to_owned(),
                    },
                )
                .await
                .unwrap();
        let p1_user = fx.h.user("p1@example.test", None).await;
        let p1 = project_member(&fx, p1_user, project, Role::ProjectAdmin).await;
        let p2_user = fx.h.user("p2@example.test", None).await;
        let p2 = project_member(&fx, p2_user, project, Role::ProjectAdmin).await;
        let mut in_project = fx.user_key(p1_user);
        in_project.project = Some(project);
        let p1_key = fx
            .keys
            .create(&p1, in_project, "p1", &body("p1"))
            .await
            .unwrap();
        let (lock, lease) = fx.lease().await;
        let my_pending = fx.pending(&lease, mine.key).await;
        let their_pending = fx.pending(&lease, theirs.key).await;
        let boss_pending = fx.pending(&lease, boss_key.key).await;
        let p1_pending = fx.pending(&lease, p1_key.key).await;
        lock.close().await;

        // The owner claims its own pending key; a member never claims someone else's.
        let own = fx
            .keys
            .claim(&fx.member, my_pending, "c1", &json!({}))
            .await
            .unwrap();
        assert_eq!(own.key, my_pending);
        assert_eq!(
            fx.keys
                .claim(&fx.member, their_pending, "c2", &json!({}))
                .await,
            Err(KeyError::Forbidden)
        );
        // Admins who may issue keys for the owner may claim on its behalf.
        fx.keys
            .claim(&org_admin, their_pending, "c3", &json!({}))
            .await
            .unwrap();
        fx.keys
            .claim(&p2, p1_pending, "c4", &json!({}))
            .await
            .unwrap();
        // A team admin is below the organization admin who owns the key.
        assert_eq!(
            fx.keys
                .claim(&fx.admin, boss_pending, "c5", &json!({}))
                .await,
            Err(KeyError::Forbidden)
        );
        assert_eq!(state_of(&fx.h.pool, boss_pending).await, "pending_claim");
    })
    .await;
}

#[tokio::test]
async fn revoke_block_unblock_respect_the_owner_ceiling() {
    bounded(async {
        let fx = fixture("keys_change_ceiling").await;
        let k = fx.issue("c1").await;
        fx.keys.block(&fx.admin, k.key).await.unwrap();
        // The owner may not lift an administrative block on its own key.
        assert_eq!(
            fx.keys.unblock(&fx.member, k.key).await,
            Err(KeyError::Forbidden)
        );
        assert_eq!(state_of(&fx.h.pool, k.key).await, "blocked");
        fx.keys.unblock(&fx.admin, k.key).await.unwrap();

        let boss = fx.h.user("boss@example.test", None).await;
        fx.h.member(boss, fx.org, None, Role::OrgAdmin).await;
        let boss_key = fx
            .keys
            .create(&fx.h.root, fx.user_key(boss), "b1", &body("b1"))
            .await
            .unwrap();
        assert_eq!(
            fx.keys.revoke(&fx.admin, boss_key.key).await,
            Err(KeyError::Forbidden)
        );
        assert_eq!(
            fx.keys.block(&fx.admin, boss_key.key).await,
            Err(KeyError::Forbidden)
        );
        assert_eq!(state_of(&fx.h.pool, boss_key.key).await, "active");
    })
    .await;
}

#[tokio::test]
async fn idempotency_key_reused_for_another_key_is_422() {
    bounded(async {
        let fx = fixture("keys_idem_target").await;
        let k1 = fx.issue("c1").await;
        let k2 = fx.issue("c2").await;
        fx.keys
            .rotate(&fx.member, k1.key, "r", &json!({}))
            .await
            .unwrap();
        assert_eq!(
            fx.keys.rotate(&fx.member, k2.key, "r", &json!({})).await,
            Err(KeyError::IdempotencyMismatch)
        );
        assert_eq!(state_of(&fx.h.pool, k2.key).await, "active");
    })
    .await;
}

#[tokio::test]
async fn project_admin_service_account_owns_only_project_keys() {
    bounded(async {
        let fx = fixture("keys_sa_project_admin").await;
        // The tenancy use case refuses the role at team level.
        let refused =
            fx.h.tenancy
                .create_service_account(
                    &fx.admin,
                    NewServiceAccount {
                        team: fx.team,
                        name: "pbot".to_owned(),
                        role: Role::ProjectAdmin,
                    },
                )
                .await;
        assert_eq!(refused, Err(TenancyError::RoleAboveActor));
        // A row with that role (the DDL allows it) owns keys only inside a project.
        let sa = ServiceAccountId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO service_accounts (id, org_id, team_id, name, role, created_by_user_id)
             VALUES ($1, $2, $3, 'pbot', 'project_admin', $4)",
            to_uuid(sa.ulid()),
            to_uuid(fx.org.ulid()),
            to_uuid(fx.team.ulid()),
            to_uuid(fx.owner.ulid())
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();
        let project =
            fx.h.tenancy
                .create_project(
                    &fx.h.root,
                    NewProject {
                        team: fx.team,
                        name: "p".to_owned(),
                    },
                )
                .await
                .unwrap();
        let team_level = request(fx.team, OwnerRef::ServiceAccount(sa));
        assert_eq!(
            fx.keys
                .create(&fx.admin, team_level.clone(), "s1", &body("s1"))
                .await,
            Err(KeyError::Forbidden)
        );
        let mut in_project = team_level;
        in_project.project = Some(project);
        let issued = fx
            .keys
            .create(&fx.admin, in_project, "s2", &body("s2"))
            .await
            .unwrap();
        assert_eq!(state_of(&fx.h.pool, issued.key).await, "active");
    })
    .await;
}

/// Registers `names` as tags of `org`.
async fn register_tags(pool: &PgPool, org: OrgId, names: &[&str]) {
    for name in names {
        sqlx::query!(
            "INSERT INTO tags (id, org_id, name) VALUES ($1, $2, $3)",
            to_uuid(Ulid::new()),
            to_uuid(org.ulid()),
            *name
        )
        .execute(pool)
        .await
        .unwrap();
    }
}

async fn allow_tags(pool: &PgPool, team: TeamId, names: &[&str]) {
    let names: Vec<String> = names.iter().map(|n| (*n).to_owned()).collect();
    sqlx::query!(
        "UPDATE teams SET allowed_tags = $2 WHERE id = $1",
        to_uuid(team.ulid()),
        &names
    )
    .execute(pool)
    .await
    .unwrap();
}

/// E-FR-1 ③ (§6.1 tag trust): a key's allowed and default tags must be allowed by its team and
/// registered in the organization, at issue and again when rotation or a claim issues a successor
/// carrying them; a member cannot issue itself a key carrying another team's tag.
#[tokio::test]
async fn key_tags_must_be_allowed_by_the_team_and_registered() {
    bounded(async {
        let fx = fixture("keys_tag_trust").await;
        let finance = fx.h.team(fx.org, "finance").await;
        register_tags(&fx.h.pool, fx.org, &["core-tag", "finance-prod"]).await;
        allow_tags(&fx.h.pool, fx.team, &["core-tag", "unregistered"]).await;
        allow_tags(&fx.h.pool, finance, &["finance-prod"]).await;
        let with_tags = |allowed: &[&str], defaults: &[&str]| KeyRequest {
            allowed_tags: allowed.iter().map(|t| (*t).to_owned()).collect(),
            default_tags: defaults.iter().map(|t| (*t).to_owned()).collect(),
            ..fx.user_key(fx.owner)
        };
        let refused = [
            ("t1", with_tags(&["finance-prod"], &[])),
            ("t2", with_tags(&[], &["finance-prod"])),
            ("t3", with_tags(&["unregistered"], &[])),
        ];
        for (idem, req) in refused {
            let issued = fx.keys.create(&fx.member, req, idem, &body(idem)).await;
            assert!(
                matches!(issued, Err(KeyError::Validation(_))),
                "{idem}: {issued:?}"
            );
        }
        let keys = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM api_keys"#)
            .fetch_one(&fx.h.pool)
            .await
            .unwrap();
        assert_eq!(keys, 0);
        let k = fx
            .keys
            .create(
                &fx.member,
                with_tags(&["core-tag"], &["core-tag"]),
                "t4",
                &body("t4"),
            )
            .await
            .unwrap();
        let (lock, lease) = fx.lease().await;
        let pending = fx.pending(&lease, k.key).await;
        lock.close().await;

        // The team no longer allows the tag: no successor carrying it is issued.
        allow_tags(&fx.h.pool, fx.team, &[]).await;
        let rotated = fx.keys.rotate(&fx.member, k.key, "r1", &json!({})).await;
        assert!(
            matches!(rotated, Err(KeyError::Validation(_))),
            "{rotated:?}"
        );
        let claimed = fx.keys.claim(&fx.member, pending, "c1", &json!({})).await;
        assert!(
            matches!(claimed, Err(KeyError::Validation(_))),
            "{claimed:?}"
        );
        assert_eq!(state_of(&fx.h.pool, k.key).await, "active");
        assert_eq!(state_of(&fx.h.pool, pending).await, "pending_claim");
    })
    .await;
}

/// Adds `user`'s membership at `(team, project)` of the fixture organization: `org_admin` at the
/// organization, `member` at a team, `project_admin` at a project.
async fn member_at(
    fx: &Fx,
    user: UserId,
    team: Option<TeamId>,
    project: Option<ProjectId>,
) -> MembershipId {
    let role = match (team, project) {
        (None, _) => Role::OrgAdmin,
        (Some(_), None) => Role::Member,
        (Some(_), Some(_)) => Role::ProjectAdmin,
    };
    let m = NewMembership {
        user,
        org: fx.org,
        team,
        project,
        role,
    };
    fx.h.tenancy.add_membership(&fx.h.root, m).await.unwrap()
}

/// An `active` key of `owner` in the fixture team (and `project`), inserted directly: it need not
/// be covered by a membership of its owner.
async fn raw_key(fx: &Fx, owner: UserId, project: Option<ProjectId>) -> ApiKeyId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, project_id, state,
                               owner_user_id, key_hash, key_prefix, issued_at)
         VALUES ($1, $1, $2, $3, $4, 'active', $5, $6, $7, now())",
        to_uuid(id),
        to_uuid(fx.org.ulid()),
        to_uuid(fx.team.ulid()),
        project.map(|p| to_uuid(p.ulid())),
        to_uuid(owner.ulid()),
        fixture_key_hash(id),
        fixture_key_prefix(id)
    )
    .execute(&fx.h.pool)
    .await
    .unwrap();
    ApiKeyId::new(id)
}

/// E-FR-1 ⑧: "a membership covers a key" has one definition, domain `membership_coverage`. The
/// SQL of key issuance (`lock_parents`: the owner needs a covering membership) and of membership
/// removal (`remove_member`: the keys in the removed membership's scope are revoked unless
/// another membership covers them) agree with it on every membership level and key scope.
#[tokio::test]
async fn membership_coverage_sql_agrees_with_the_domain_rule() {
    bounded(async {
        let fx = &fixture("keys_membership_coverage").await;
        let other = fx.h.team(fx.org, "other").await;
        let project = |name: &str| NewProject {
            team: fx.team,
            name: name.to_owned(),
        };
        let p1 =
            fx.h.tenancy
                .create_project(&fx.h.root, project("p1"))
                .await
                .unwrap();
        let p2 =
            fx.h.tenancy
                .create_project(&fx.h.root, project("p2"))
                .await
                .unwrap();
        let memberships = [
            (None, None),
            (Some(fx.team), None),
            (Some(other), None),
            (Some(fx.team), Some(p1)),
            (Some(fx.team), Some(p2)),
        ];
        let mut n = 0;
        for (team, project) in memberships {
            for key_project in [None, Some(p1)] {
                n += 1;
                let case = format!("{team:?}/{project:?} over a key of {key_project:?}");
                let covers = membership_coverage(team, project, fx.team, key_project).is_some();
                let user = |who: &str| {
                    let email = format!("{who}{n}@example.test");
                    async move { fx.h.user(&email, None).await }
                };
                let issue = |owner: UserId, idem: String| {
                    let req = KeyRequest {
                        project: key_project,
                        ..fx.user_key(owner)
                    };
                    async move { fx.keys.create(&fx.h.root, req, &idem, &body(&idem)).await }
                };

                // Issuance: the owner's only membership must cover the key.
                let a = user("a").await;
                member_at(fx, a, team, project).await;
                let issued = issue(a, format!("a{n}")).await;
                if covers {
                    assert!(issued.is_ok(), "{case}: {issued:?}");
                } else {
                    assert_eq!(issued, Err(KeyError::OwnerUnavailable), "{case}");
                }

                // Removal: the owner's keys in the removed membership's scope are revoked.
                let b = user("b").await;
                let only = member_at(fx, b, team, project).await;
                let key = raw_key(fx, b, key_project).await;
                fx.h.tenancy.remove_member(&fx.h.root, only).await.unwrap();
                let revoked = state_of(&fx.h.pool, key).await == "revoked";
                assert_eq!(revoked, covers, "remove {case}");

                // Removing the organization membership keeps the keys another one covers.
                if team.is_some() {
                    let c = user("c").await;
                    let org_wide = member_at(fx, c, None, None).await;
                    member_at(fx, c, team, project).await;
                    let key = issue(c, format!("c{n}")).await.unwrap().key;
                    fx.h.tenancy
                        .remove_member(&fx.h.root, org_wide)
                        .await
                        .unwrap();
                    let revoked = state_of(&fx.h.pool, key).await == "revoked";
                    assert_eq!(revoked, !covers, "keep {case}");
                }
            }
        }
    })
    .await;
}

/// A monthly hard budget of `hard`.
fn key_budget(hard: &str) -> LimitPolicy {
    LimitPolicy {
        budget: Some(Budget {
            hard_limit: Some(Money::new(Decimal::from_str_exact(hard).unwrap())),
            soft_limit: None,
            period: BudgetPeriod::Month,
        }),
        ..LimitPolicy::default()
    }
}

/// E-FR-2: limit writes through two keys of one lineage both land on the root row, serialized
/// by its lock: they get different `limit_version`s and the account copy is the later commit's.
#[tokio::test]
async fn lineage_limit_writes_serialize_on_the_root() {
    bounded(async {
        let fx = fixture("keys_lineage_limit_race").await;
        let k0 = fx.issue("l0").await.key;
        let k1 = fx
            .keys
            .rotate(&fx.member, k0, "l1", &json!({}))
            .await
            .unwrap()
            .key;
        // The lineage's current-period key account, as an earlier admission left it.
        sqlx::query!(
            "INSERT INTO budget_accounts (id, scope_kind, scope_id, period_type, period_start,
                                          hard_limit, policy_version)
             VALUES ($1, 'key', $2, 'month',
                     date_trunc('month', transaction_timestamp() AT TIME ZONE 'UTC')::date,
                     1.00, 1)",
            to_uuid(Ulid::new()),
            k0.to_string()
        )
        .execute(&fx.h.pool)
        .await
        .unwrap();

        let mut holder = fx.h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM api_keys WHERE id = $1 FOR UPDATE",
            to_uuid(k0.ulid())
        )
        .fetch_one(&mut *holder)
        .await
        .unwrap();
        let pools = own_pools(&fx, 2, false).await;
        let tenancy = Tenancy::new(PgTenancyRepo::new(&pools), UlidGen, LicenseHandle::new().0);
        let root = &fx.h.root;
        let first =
            tenancy.set_limit_policy(root, LimitTarget::Key(k0), Some(key_budget("0.50")), 1);
        let second = async {
            wait_for_lock_waiters(&fx.h.pool, 1).await;
            tenancy
                .set_limit_policy(root, LimitTarget::Key(k1), Some(key_budget("0.40")), 2)
                .await
        };
        let release = async {
            wait_for_lock_waiters(&fx.h.pool, 2).await;
            holder.commit().await.unwrap();
        };
        let (first, second, ()) = tokio::join!(first, second, release);
        pools.close().await.unwrap();
        assert_eq!((first, second), (Ok(2), Ok(3)));
        let root_row = sqlx::query!(
            "SELECT limit_policy, limit_version FROM api_keys WHERE id = $1",
            to_uuid(k0.ulid())
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        let stored: LimitPolicy = serde_json::from_value(root_row.limit_policy.unwrap()).unwrap();
        assert_eq!((stored, root_row.limit_version), (key_budget("0.40"), 3));
        let successor_policy = sqlx::query_scalar!(
            "SELECT limit_policy FROM api_keys WHERE id = $1",
            to_uuid(k1.ulid())
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(successor_policy, None);
        let copy = sqlx::query!(
            "SELECT hard_limit, policy_version FROM budget_accounts
              WHERE scope_kind = 'key' AND scope_id = $1",
            k0.to_string()
        )
        .fetch_one(&fx.h.pool)
        .await
        .unwrap();
        assert_eq!(
            (copy.hard_limit, copy.policy_version),
            (Some(Decimal::new(40, 2)), 3)
        );
    })
    .await;
}

async fn stored_cache_controls(pool: &PgPool, key: ApiKeyId) -> Option<Vec<String>> {
    sqlx::query_scalar!(
        r#"SELECT allowed_cache_controls AS "controls?" FROM api_keys WHERE id = $1"#,
        to_uuid(key.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn cache_control_list_is_stored_with_the_key_and_kept_by_its_successor() {
    bounded(async {
        let fx = fixture("keys_cache_controls").await;
        let listed = fx
            .keys
            .create(
                &fx.member,
                KeyRequest {
                    allowed_cache_controls: Some(vec!["no-cache".to_owned(), "ttl".to_owned()]),
                    ..fx.user_key(fx.owner)
                },
                "cc-1",
                &body("cc"),
            )
            .await
            .unwrap();
        let plain = fx.issue("cc-2").await;
        let expected = Some(vec!["no-cache".to_owned(), "ttl".to_owned()]);
        assert_eq!(
            stored_cache_controls(&fx.h.pool, listed.key).await,
            expected
        );
        assert_eq!(stored_cache_controls(&fx.h.pool, plain.key).await, None);
        let none_allowed = fx
            .keys
            .create(
                &fx.member,
                KeyRequest {
                    allowed_cache_controls: Some(Vec::new()),
                    ..fx.user_key(fx.owner)
                },
                "cc-3",
                &body("cc3"),
            )
            .await
            .unwrap();
        assert_eq!(
            stored_cache_controls(&fx.h.pool, none_allowed.key).await,
            Some(Vec::new()),
            "an empty list is kept as an empty list, not as no list"
        );

        let next = fx
            .keys
            .rotate(&fx.admin, listed.key, "cc-r", &json!({}))
            .await
            .unwrap();
        assert_eq!(
            stored_cache_controls(&fx.h.pool, next.key).await,
            expected,
            "a rotated key may not set controls its predecessor could not"
        );
    })
    .await;
}

#[tokio::test]
async fn cache_control_list_names_only_known_cache_controls() {
    bounded(async {
        let fx = fixture("keys_cache_controls_invalid").await;
        for bad in ["namespace", "no_cache", "TTL", ""] {
            let refused = fx
                .keys
                .create(
                    &fx.member,
                    KeyRequest {
                        allowed_cache_controls: Some(vec!["ttl".to_owned(), bad.to_owned()]),
                        ..fx.user_key(fx.owner)
                    },
                    "cc-bad",
                    &body("cc"),
                )
                .await;
            assert!(
                matches!(refused, Err(KeyError::Validation(_))),
                "`{bad}` is not a cache control: {refused:?}"
            );
        }
        assert_eq!(
            idempotency_rows(&fx.h.pool).await,
            0,
            "nothing was recorded"
        );
    })
    .await;
}
