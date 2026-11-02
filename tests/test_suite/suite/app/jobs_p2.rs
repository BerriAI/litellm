//! P2 background jobs (plan Task 16 Step 4b, R3; D28).

use std::time::Duration;

use litellm_app::jobs::{IdempotencyCleanup, Job, Schedule};
use litellm_domain::ids::InstanceId;
use litellm_infra_postgres::idempotency::PgIdempotencyRepo;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::jobs::{JobError, JobLock};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use ulid::Ulid;

use crate::support::bounded;

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn idempotency_records_expire() {
    bounded(async {
        let db = TestDb::fresh("jobs_p2_idempotency_expire").unwrap();
        let pool = db.pool().await.unwrap();
        let cfg = PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-jobs-p2".to_owned(),
            close_timeout: Duration::from_secs(30),
        };
        let pools = PgPools::connect(&cfg).await.unwrap();
        sqlx::query!(
            "INSERT INTO idempotency_keys (principal_id, key, request_sha256, completed,
                                           resource_id, expires_at)
             SELECT 'user:01J0000000000000000000000', k, repeat('a', 64), true, 'x', at
               FROM (VALUES ('expired', now() - interval '1 second'),
                            ('live', now() + interval '1 hour')) AS v(k, at)"
        )
        .execute(&pool)
        .await
        .unwrap();
        let job = IdempotencyCleanup {
            repo: PgIdempotencyRepo::new(&pools),
        };
        assert_eq!(job.name().0, "idempotency_cleanup");
        assert_eq!(job.schedule(), Schedule::Every(Duration::from_secs(3600)));
        assert!(job.admin_only());

        let lock = PgJobLock::connect(
            &SecretValue::new(db.url()),
            InstanceId::new(Ulid::new()),
            &pools,
            Duration::from_secs(5),
        )
        .await
        .unwrap();
        let stale = lock.try_acquire(job.name()).await.unwrap().unwrap();
        lock.release(&stale).await.unwrap();
        let lease = lock.try_acquire(job.name()).await.unwrap().unwrap();
        let fenced = job.run_once(&stale).await;
        assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
        let keys = |pool: sqlx::PgPool| async move {
            sqlx::query_scalar!("SELECT key FROM idempotency_keys ORDER BY key")
                .fetch_all(&pool)
                .await
                .unwrap()
        };
        assert_eq!(keys(pool.clone()).await, ["expired", "live"]);

        job.run_once(&lease).await.unwrap();
        assert_eq!(keys(pool.clone()).await, ["live"]);
        lock.release(&lease).await.unwrap();
        lock.close().await;
        pools.close().await.unwrap();
    })
    .await;
}

// Key lifecycle and PTU fixed-cost accrual jobs (plan Task 22; design §8.16, A.3.10 #8, #13; D27,
// D30, D36; ruling E-T16-1).
mod lifecycle_and_ptu {
    use std::str::FromStr;
    use std::time::Duration;

    use jiff::civil::time;
    use jiff::tz::TimeZone;
    use jiff::{SignedDuration, Timestamp};
    use litellm_app::UlidGen;
    use litellm_app::admin::keys::OwnerRef;
    use litellm_app::auth::{AuthConfig, AuthError};
    use litellm_app::jobs::{
        DEFAULT_PTU_LOOKBACK_DAYS, Job, KeyLifecycle, PtuAccrual, PtuConfigError, Schedule,
        align_daily,
    };
    use litellm_domain::billing::ptu::{DailyCharge, daily_charge};
    use litellm_domain::ids::{ApiKeyId, DeploymentId, ModelGroupId, OrgId, TeamId};
    use litellm_domain::keys::RotationPolicy;
    use litellm_domain::limits::{Budget, BudgetPeriod, LimitPolicy};
    use litellm_domain::money::Money;
    use litellm_domain::usage::ServiceUnit;
    use litellm_domain::usage::detail::UsageDetail;
    use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
    use litellm_infra_postgres::ids::{to_uuid, ts_to_micros};
    use litellm_infra_postgres::jobs::PgJobLock;
    use litellm_infra_postgres::keys::PgKeyRepo;
    use litellm_ports::clock::Clock;
    use litellm_ports::jobs::{JobError, JobLock, JobName, LeaderLease};
    use litellm_ports::keys::KeyRepo;
    use litellm_test_suite::spans::SpanCapture;
    use litellm_util::secret::SecretValue;
    use rust_decimal::Decimal;
    use serde_json::json;
    use sqlx::PgPool;
    use ulid::Ulid;

    use crate::app::auth::start;
    use crate::app::keys::{Fx, TestClock, body, fixture, request};
    use crate::app::tenancy::{Harness, harness};
    use crate::infra_postgres::billing::{activate_embedded_catalog, counted, statement_counts};
    use crate::support::{LogBuf, bounded};

    type Lifecycle = KeyLifecycle<PgKeyRepo, TestClock, UlidGen>;
    type Ptu = PtuAccrual<PgBillingRepo, TestClock, UlidGen>;

    fn lifecycle(fx: &Fx) -> Lifecycle {
        lifecycle_paged(fx, 1000)
    }

    fn lifecycle_paged(fx: &Fx, batch: u32) -> Lifecycle {
        KeyLifecycle {
            repo: PgKeyRepo::new(&fx.h.pools),
            clock: fx.clock.clone(),
            ids: UlidGen,
            policy: RotationPolicy::default(),
            batch,
        }
    }

    async fn lock(h: &Harness) -> PgJobLock {
        PgJobLock::connect(
            &SecretValue::new(h.db.url()),
            litellm_domain::ids::InstanceId::new(Ulid::new()),
            &h.pools,
            Duration::from_secs(5),
        )
        .await
        .unwrap()
    }

    async fn lease_of(lock: &PgJobLock, job: JobName) -> LeaderLease {
        lock.try_acquire(job).await.unwrap().unwrap()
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

    /// `(key_lifecycle events, audit rows)` written so far.
    async fn lifecycle_rows(pool: &PgPool, event: &str) -> (i64, i64) {
        let r = sqlx::query!(
            r#"SELECT (SELECT count(*) FROM event_outbox
                        WHERE kind = 'key_lifecycle' AND metadata->>'event' = $1) AS "events!",
                      (SELECT count(*) FROM audit_log) AS "audits!""#,
            event
        )
        .fetch_one(pool)
        .await
        .unwrap();
        (r.events, r.audits)
    }

    #[tokio::test]
    #[serial_test::serial(pg_heavy)]
    async fn grace_elapsed_expires_rotating_key() {
        bounded(async {
            let fx = fixture("jobs_p2_grace_elapsed").await;
            let old = fx.issue("k-1").await;
            let run = start(&fx, "jobs_p2_grace_elapsed", AuthConfig::default()).await;
            let new = fx
                .keys
                .rotate(&fx.member, old.key, "rot-1", &json!({}))
                .await
                .unwrap();
            assert_eq!(run.auth(&old.secret).await.unwrap().key, old.key);
            let job = lifecycle(&fx);
            assert_eq!(job.name().0, "key_lifecycle");
            assert_eq!(job.schedule(), Schedule::Every(Duration::from_secs(60)));
            assert!(job.admin_only());
            let lock = lock(&fx.h).await;
            let lease = lease_of(&lock, job.name()).await;

            // Inside the grace period nothing changes.
            job.run_once(&lease).await.unwrap();
            assert_eq!(state_of(&fx.h.pool, old.key).await, "rotating");

            fx.clock
                .advance(SignedDuration::from_hours(24) + SignedDuration::from_secs(1));
            let audits = fx.h.audit_rows().await;
            job.run_once(&lease).await.unwrap();
            assert_eq!(state_of(&fx.h.pool, old.key).await, "expired");
            assert_eq!(state_of(&fx.h.pool, new.key).await, "active");
            // A job write: one key_lifecycle event, no audit row (E-T16-1).
            assert_eq!(
                lifecycle_rows(&fx.h.pool, "grace_elapsed").await,
                (1, audits)
            );
            // The snapshot is stale against the advanced clock (`NotReady`) until the reload
            // the job's revision bump triggers has landed.
            let r = run
                .auth_until(&old.secret, Duration::from_secs(10), |r| {
                    *r == Err(AuthError::Unauthenticated)
                })
                .await;
            assert_eq!(r, Err(AuthError::Unauthenticated));
            assert_eq!(run.auth(&new.secret).await.unwrap().key, new.key);
            lock.release(&lease).await.unwrap();
            lock.close().await;
            run.stop().await;
        })
        .await;
    }

    #[tokio::test]
    async fn unclaimed_pending_expires_without_touching_predecessor() {
        bounded(async {
            let fx = fixture("jobs_p2_pending_expires").await;
            let k = fx.issue("k-1").await;
            let job = lifecycle(&fx);
            let lock = lock(&fx.h).await;
            let lease = lease_of(&lock, job.name()).await;
            let pending = fx.pending(&lease, k.key).await;
            fx.clock.advance(RotationPolicy::default().claim_window);
            job.run_once(&lease).await.unwrap();
            assert_eq!(state_of(&fx.h.pool, pending).await, "expired");
            assert_eq!(state_of(&fx.h.pool, k.key).await, "active");
            let (events, _) = lifecycle_rows(&fx.h.pool, "claim_expired").await;
            assert_eq!(events, 1);
            lock.release(&lease).await.unwrap();
            lock.close().await;
        })
        .await;
    }

    /// `next_rotation_at` of `key` in microseconds.
    async fn next_rotation_us(pool: &PgPool, key: ApiKeyId) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT (extract(epoch from next_rotation_at) * 1000000)::bigint AS "us!"
                 FROM api_keys WHERE id = $1"#,
            to_uuid(key.ulid())
        )
        .fetch_one(pool)
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn auto_rotation_creates_one_pending_even_on_retry() {
        bounded(async {
            let fx = fixture("jobs_p2_auto_rotation").await;
            let issued_at = fx.clock.now();
            let mut req = request(fx.team, OwnerRef::User(fx.owner));
            req.rotation_interval = Some(Duration::from_secs(3600));
            let k = fx
                .keys
                .create(&fx.member, req, "rot-k", &body("rot-k"))
                .await
                .unwrap();
            let hour = SignedDuration::from_hours(1);
            assert_eq!(
                next_rotation_us(&fx.h.pool, k.key).await,
                ts_to_micros(issued_at.checked_add(hour).unwrap())
            );
            let job = lifecycle(&fx);
            let lock = lock(&fx.h).await;
            let lease = lease_of(&lock, job.name()).await;
            fx.clock.advance(SignedDuration::from_mins(90));
            job.run_once(&lease).await.unwrap();
            // A retried run finds the rotation already done.
            job.run_once(&lease).await.unwrap();
            let pending = sqlx::query!(
                r#"SELECT count(*) AS "n!",
                          bool_and(issued_at IS NULL AND key_hash IS NULL) AS "secretless!",
                          min((extract(epoch from claim_expires_at) * 1000000)::bigint)
                            AS "claim_us!"
                     FROM api_keys WHERE predecessor_key_id = $1 AND state = 'pending_claim'"#,
                to_uuid(k.key.ulid())
            )
            .fetch_one(&fx.h.pool)
            .await
            .unwrap();
            assert_eq!(pending.n, 1);
            assert!(pending.secretless);
            assert_eq!(
                pending.claim_us,
                ts_to_micros(
                    fx.clock
                        .now()
                        .checked_add(RotationPolicy::default().claim_window)
                        .unwrap()
                )
            );
            assert_eq!(
                next_rotation_us(&fx.h.pool, k.key).await,
                ts_to_micros(issued_at.checked_add(hour * 2).unwrap())
            );
            assert_eq!(state_of(&fx.h.pool, k.key).await, "active");
            let (events, _) = lifecycle_rows(&fx.h.pool, "rotation_pending").await;
            assert_eq!(events, 1);
            lock.release(&lease).await.unwrap();
            lock.close().await;
        })
        .await;
    }

    #[tokio::test]
    async fn expired_blocked_key_becomes_expired() {
        bounded(async {
            let fx = fixture("jobs_p2_blocked_expires").await;
            let mut req = request(fx.team, OwnerRef::User(fx.owner));
            req.expires_at = Some(
                fx.clock
                    .now()
                    .checked_add(SignedDuration::from_hours(1))
                    .unwrap(),
            );
            let k = fx
                .keys
                .create(&fx.member, req, "exp-k", &body("exp-k"))
                .await
                .unwrap();
            fx.keys.block(&fx.admin, k.key).await.unwrap();
            assert_eq!(state_of(&fx.h.pool, k.key).await, "blocked");
            let job = lifecycle(&fx);
            let lock = lock(&fx.h).await;
            let lease = lease_of(&lock, job.name()).await;
            job.run_once(&lease).await.unwrap();
            assert_eq!(state_of(&fx.h.pool, k.key).await, "blocked");
            fx.clock.advance(SignedDuration::from_hours(2));
            // A deposed leader changes nothing.
            lock.release(&lease).await.unwrap();
            let current = lease_of(&lock, job.name()).await;
            let fenced = job.run_once(&lease).await;
            assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
            assert_eq!(state_of(&fx.h.pool, k.key).await, "blocked");
            job.run_once(&current).await.unwrap();
            assert_eq!(state_of(&fx.h.pool, k.key).await, "expired");
            lock.release(&current).await.unwrap();
            lock.close().await;
        })
        .await;
    }

    #[tokio::test]
    async fn skipped_keys_are_logged_and_never_block_the_rest() {
        bounded(async {
            let logs = LogBuf::default();
            let subscriber = tracing_subscriber::fmt()
                .with_writer(logs.clone())
                .with_ansi(false)
                .finish();
            let _guard = litellm_test_suite::spans::set_thread_default(subscriber);

            let fx = fixture("jobs_p2_skips_never_block").await;
            let job = lifecycle_paged(&fx, 2);
            let lock = lock(&fx.h).await;
            let lease = lease_of(&lock, job.name()).await;
            // Three rotation-due keys of an owner that becomes unavailable (due first).
            let other = fx.h.user("gone@example.test", None).await;
            let gone =
                fx.h.member(
                    other,
                    fx.org,
                    Some(fx.team),
                    litellm_domain::authz::Role::Member,
                )
                .await;
            let mut stuck = Vec::new();
            for i in 0..3 {
                let mut req = request(fx.team, OwnerRef::User(other));
                req.rotation_interval = Some(Duration::from_secs(3600));
                let idem = format!("stuck-{i}");
                let k = fx
                    .keys
                    .create(&gone, req, &idem, &body(&idem))
                    .await
                    .unwrap();
                stuck.push(k.key);
            }
            stuck.sort();
            // A rotation-due key that already has its pending claim: never scanned again.
            let mut req = request(fx.team, OwnerRef::User(fx.owner));
            req.rotation_interval = Some(Duration::from_secs(3600));
            let claimed = fx
                .keys
                .create(&fx.member, req, "claimed", &body("claimed"))
                .await
                .unwrap();
            fx.pending(&lease, claimed.key).await;
            // An expiring key, due after all of them.
            let mut req = request(fx.team, OwnerRef::User(fx.owner));
            req.expires_at = Some(
                fx.clock
                    .now()
                    .checked_add(SignedDuration::from_hours(2))
                    .unwrap(),
            );
            let expiring = fx
                .keys
                .create(&fx.member, req, "expiring", &body("expiring"))
                .await
                .unwrap();
            // Fault injection: the owner is disabled without the user-disable cascade.
            sqlx::query!(
                "UPDATE users SET status = 'disabled' WHERE id = $1",
                to_uuid(other.ulid())
            )
            .execute(&fx.h.pool)
            .await
            .unwrap();
            fx.clock.advance(SignedDuration::from_hours(3));

            let due = PgKeyRepo::new(&fx.h.pools)
                .due_keys(fx.clock.now(), None, 10)
                .await
                .unwrap();
            let ids: Vec<ApiKeyId> = due.iter().map(|k| k.id).collect();
            assert_eq!(&ids[..3], &stuck[..], "ordered by due time, then id");
            assert_eq!(ids.len(), 4);
            assert_eq!(ids[3], expiring.key);
            assert!(!ids.contains(&claimed.key));

            // Pages of 2: the three skipped keys come first and the run still reaches the
            // expiring key, logs each skip and succeeds.
            job.run_once(&lease).await.unwrap();
            assert_eq!(state_of(&fx.h.pool, expiring.key).await, "expired");
            for key in &stuck {
                assert_eq!(state_of(&fx.h.pool, *key).await, "active");
                let pending = sqlx::query_scalar!(
                    r#"SELECT count(*) AS "n!" FROM api_keys WHERE predecessor_key_id = $1"#,
                    to_uuid(key.ulid())
                )
                .fetch_one(&fx.h.pool)
                .await
                .unwrap();
                assert_eq!(pending, 0);
            }
            let text = logs.text();
            assert_eq!(text.matches("key_lifecycle_skipped").count(), 3, "{text}");
            assert_eq!(
                text.matches("key owner is unavailable").count(),
                3,
                "{text}"
            );
            lock.release(&lease).await.unwrap();
            lock.close().await;
        })
        .await;
    }

    #[test]
    fn align_daily_waits_until_0015() {
        let at = time(0, 15, 0, 0);
        let on = |hh: i8, mm: i8| {
            jiff::civil::date(2026, 11, 2)
                .at(hh, mm, 0, 0)
                .to_zoned(TimeZone::UTC)
                .unwrap()
                .timestamp()
        };
        assert_eq!(align_daily(on(0, 10), at), Duration::from_secs(5 * 60));
        assert_eq!(
            align_daily(on(0, 20), at),
            Duration::from_secs(23 * 3600 + 55 * 60)
        );
        // Exactly at the slot the next run is a whole day away.
        assert_eq!(align_daily(on(0, 15), at), Duration::from_secs(86_400));
    }

    fn utc(y: i16, m: i8, d: i8, hh: i8, mm: i8) -> Timestamp {
        jiff::civil::date(y, m, d)
            .at(hh, mm, 0, 0)
            .to_zoned(TimeZone::UTC)
            .unwrap()
            .timestamp()
    }

    #[test]
    fn ptu_daily_charge_follows_d30() {
        let (start, end) = (utc(2026, 11, 1, 0, 0), utc(2026, 11, 2, 0, 0));
        let rate = dec("1.50");
        let full = daily_charge(start, end, utc(2026, 10, 1, 0, 0), true, 2, rate).unwrap();
        assert_eq!(
            full,
            Some(DailyCharge {
                hours: 24,
                amount: Money::new(dec("72.00"))
            })
        );
        // Created 10:20: ceil(13 h 40 min) = 14 h.
        let partial = daily_charge(start, end, utc(2026, 11, 1, 10, 20), true, 2, rate).unwrap();
        assert_eq!(
            partial,
            Some(DailyCharge {
                hours: 14,
                amount: Money::new(dec("42.00"))
            })
        );
        // Exactly one hour left: no rounding up.
        let hour = daily_charge(start, end, utc(2026, 11, 1, 23, 0), true, 2, rate).unwrap();
        assert_eq!(hour.map(|c| c.hours), Some(1));
        assert_eq!(
            daily_charge(start, end, utc(2026, 10, 1, 0, 0), false, 2, rate),
            Ok(None)
        );
        assert_eq!(daily_charge(start, end, end, true, 2, rate), Ok(None));
    }

    /// A PTU fixture: a fresh database with the real catalog active, one organization (with its
    /// `org-system` team) and the platform system organization and team.
    struct PtuFx {
        h: Harness,
        clock: TestClock,
        org: OrgId,
        org_system: TeamId,
        platform_team: TeamId,
        /// The billing repository's accrual lookback.
        repo_lookback_days: u32,
        /// Start of the UTC day before the clock's.
        day_start: Timestamp,
    }

    impl PtuFx {
        async fn open(case: &str, repo_lookback_days: u32) -> PtuFx {
            let h = harness(case).await;
            activate_embedded_catalog(&h.db).await;
            let org = h.org("acme").await;
            let org_system = TeamId::new(Ulid::from_bytes(
                sqlx::query_scalar!(
                    "SELECT id FROM teams WHERE org_id = $1 AND is_system",
                    to_uuid(org.ulid())
                )
                .fetch_one(&h.pool)
                .await
                .unwrap()
                .into_bytes(),
            ));
            let (platform_org, platform_team) = (Ulid::new(), Ulid::new());
            sqlx::query!(
                "WITH o AS (INSERT INTO organizations (id, name, is_system)
                            VALUES ($1, 'platform-system', true))
                 INSERT INTO teams (id, org_id, name, is_system)
                 VALUES ($2, $1, 'platform-system', true)",
                to_uuid(platform_org),
                to_uuid(platform_team)
            )
            .execute(&h.pool)
            .await
            .unwrap();
            let clock = TestClock::new();
            let mut fx = PtuFx {
                h,
                clock,
                org,
                org_system,
                platform_team: TeamId::new(platform_team),
                repo_lookback_days,
                day_start: Timestamp::UNIX_EPOCH,
            };
            fx.day_start = fx.yesterday_start();
            fx
        }

        /// Start of the UTC day before the clock's current day.
        fn yesterday_start(&self) -> Timestamp {
            self.clock
                .now()
                .to_zoned(TimeZone::UTC)
                .date()
                .yesterday()
                .unwrap()
                .to_zoned(TimeZone::UTC)
                .unwrap()
                .timestamp()
        }

        fn job(&self, lookback_days: u32) -> Ptu {
            PtuAccrual::new(
                self.repo(),
                self.clock.clone(),
                UlidGen,
                lookback_days,
                ARCHIVE_OLDER_THAN,
            )
            .unwrap()
        }

        fn repo(&self) -> PgBillingRepo {
            PgBillingRepo::new(
                &self.h.pools,
                BillingConfig {
                    lease_ttl: Duration::from_secs(600),
                    accrual_lookback_days: self.repo_lookback_days,
                },
            )
        }

        /// A PTU deployment (2 PTU at 1.50 per PTU-hour) of a new group owned by `owner`,
        /// created at `created_at`.
        async fn deployment(
            &self,
            owner: Option<OrgId>,
            created_at: Timestamp,
            enabled: bool,
        ) -> (DeploymentId, ModelGroupId) {
            let group = self
                .h
                .insert_group(owner, &format!("ptu-{}", Ulid::new()))
                .await;
            let id = DeploymentId::new(Ulid::new());
            sqlx::query!(
                "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint,
                                          admin_state, ptu_count, cost_per_ptu_per_hour,
                                          created_at)
                 VALUES ($1, $2, $3, 'azure', '{}', $4, 2, 1.50,
                         timestamptz 'epoch' + $5::bigint * interval '1 microsecond')",
                to_uuid(id.ulid()),
                to_uuid(group.ulid()),
                owner.map(|o| to_uuid(o.ulid())),
                if enabled { "enabled" } else { "disabled" },
                ts_to_micros(created_at)
            )
            .execute(&self.h.pool)
            .await
            .unwrap();
            (id, group)
        }

        /// Gives `team` a monthly hard budget of 1000.
        async fn budget(&self, team: TeamId) {
            let policy = LimitPolicy {
                budget: Some(Budget {
                    hard_limit: Some(Money::new(Decimal::from(1000))),
                    soft_limit: None,
                    period: BudgetPeriod::Month,
                }),
                ..LimitPolicy::default()
            };
            sqlx::query!(
                "UPDATE teams SET limit_policy = $2 WHERE id = $1",
                to_uuid(team.ulid()),
                serde_json::to_value(&policy).unwrap()
            )
            .execute(&self.h.pool)
            .await
            .unwrap();
        }

        /// `(period_start, settled)` of `team`'s own monthly accounts.
        async fn accounts(&self, team: TeamId) -> Vec<(String, Decimal)> {
            sqlx::query!(
                r#"SELECT period_start::text AS "period!", settled FROM budget_accounts
                    WHERE scope_kind = 'team' AND scope_id = $1 AND resource_id IS NULL
                    ORDER BY period_start"#,
                team.to_string()
            )
            .fetch_all(&self.h.pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| (r.period, r.settled))
            .collect()
        }

        async fn settled(&self, team: TeamId) -> Decimal {
            self.accounts(team).await.iter().map(|(_, s)| *s).sum()
        }

        async fn set_team_deleted(&self, team: TeamId, deleted: bool) {
            sqlx::query!(
                "UPDATE teams SET deleted_at = CASE WHEN $2 THEN now() END WHERE id = $1",
                to_uuid(team.ulid()),
                deleted
            )
            .execute(&self.h.pool)
            .await
            .unwrap();
        }

        async fn operations(&self, deployment: DeploymentId) -> Vec<PtuOp> {
            sqlx::query_as!(
                PtuOp,
                r#"SELECT o.team_id, o.origin, o.role, o.settlement_basis, o.settled_amount,
                          o.request_id,
                          (extract(epoch FROM o.period_anchor) * 1000000)::bigint AS "anchor_us!",
                          (extract(epoch FROM o.event_at) * 1000000)::bigint AS "event_us!",
                          s.detail AS "detail?"
                     FROM billing_operations o
                     LEFT JOIN spend_events s ON s.operation_id = o.id
                    WHERE o.deployment_id = $1
                    ORDER BY o.period_anchor"#,
                to_uuid(deployment.ulid())
            )
            .fetch_all(&self.h.pool)
            .await
            .unwrap()
        }

        /// `(dedup_key, metadata)` of every `failed_tracking_spend` row.
        async fn alerts(&self) -> Vec<(String, serde_json::Value)> {
            sqlx::query!(
                r#"SELECT dedup_key AS "dedup!", metadata FROM event_outbox
                    WHERE kind = 'failed_tracking_spend' ORDER BY created_seq"#
            )
            .fetch_all(&self.h.pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| (r.dedup, r.metadata))
            .collect()
        }
    }

    struct PtuOp {
        team_id: sqlx::types::Uuid,
        origin: String,
        role: String,
        settlement_basis: Option<String>,
        settled_amount: Option<Decimal>,
        request_id: sqlx::types::Uuid,
        anchor_us: i64,
        event_us: i64,
        detail: Option<serde_json::Value>,
    }

    fn dec(text: &str) -> Decimal {
        Decimal::from_str(text).unwrap()
    }

    fn provisioned_seconds(op: &PtuOp) -> Decimal {
        let detail: UsageDetail = serde_json::from_value(op.detail.clone().unwrap()).unwrap();
        let UsageDetail::Service { usage, .. } = detail else {
            panic!("not a service detail: {detail:?}");
        };
        usage.service[&ServiceUnit::ProvisionedSeconds].value()
    }

    /// The billing archive's default age threshold (Task 12).
    const ARCHIVE_OLDER_THAN: Duration = Duration::from_secs(30 * 86_400);

    #[tokio::test]
    async fn ptu_lookback_stays_inside_the_archive_horizon() {
        bounded(async {
            let fx = PtuFx::open("jobs_p2_ptu_lookback_bound", 7).await;
            let new = |days| {
                PtuAccrual::new(
                    fx.repo(),
                    fx.clock.clone(),
                    UlidGen,
                    days,
                    ARCHIVE_OLDER_THAN,
                )
                .map(|_| ())
            };
            assert_eq!(new(0), Err(PtuConfigError::NoDays));
            // 29 days back plus the partial current day reach 30 days: refused (E-T12-1).
            assert_eq!(
                new(29),
                Err(PtuConfigError::BeyondArchive { lookback_days: 29 })
            );
            assert_eq!(new(28), Ok(()));
            assert_eq!(new(DEFAULT_PTU_LOOKBACK_DAYS), Ok(()));
        })
        .await;
    }

    #[tokio::test]
    async fn ptu_accrues_once_per_deployment_day() {
        bounded(async {
            let fx = PtuFx::open("jobs_p2_ptu_once", 7).await;
            let before = fx
                .day_start
                .checked_sub(SignedDuration::from_hours(24))
                .unwrap();
            let (private, _) = fx.deployment(Some(fx.org), before, true).await;
            let (global, _) = fx.deployment(None, before, true).await;
            fx.budget(fx.org_system).await;
            let job = fx.job(1);
            assert_eq!(job.name().0, "ptu_fixed_cost");
            assert_eq!(job.schedule(), Schedule::DailyAt(time(0, 15, 0, 0)));
            assert!(job.admin_only());
            let lock = lock(&fx.h).await;
            let lease = lease_of(&lock, job.name()).await;

            job.run_once(&lease).await.unwrap();
            for (deployment, team) in [(private, fx.org_system), (global, fx.platform_team)] {
                let ops = fx.operations(deployment).await;
                assert_eq!(ops.len(), 1);
                let op = &ops[0];
                assert_eq!(op.team_id, to_uuid(team.ulid()));
                assert_eq!(op.origin, "system");
                assert_eq!(op.role, "primary");
                assert_eq!(op.settlement_basis.as_deref(), Some("contract_estimated"));
                assert_eq!(op.settled_amount, Some(dec("72.00")));
                assert_eq!(provisioned_seconds(op), Decimal::from(86_400));
                // The request id's time part and the period anchor are the settled day (D30,
                // E-T22-1).
                let request = Ulid::from_bytes(op.request_id.into_bytes());
                assert_eq!(
                    i64::try_from(request.timestamp_ms()).unwrap(),
                    fx.day_start.as_millisecond()
                );
                assert_eq!(op.anchor_us, ts_to_micros(fx.day_start));
            }
            assert_eq!(fx.settled(fx.org_system).await, dec("72.00"));

            // A rerun of the same day reads the existing accruals back.
            job.run_once(&lease).await.unwrap();
            assert_eq!(fx.operations(private).await.len(), 1);
            assert_eq!(fx.operations(global).await.len(), 1);
            assert_eq!(fx.settled(fx.org_system).await, dec("72.00"));
            lock.release(&lease).await.unwrap();
            lock.close().await;
        })
        .await;
    }

    #[tokio::test]
    async fn ptu_partial_first_day_and_disabled() {
        bounded(async {
            let fx = PtuFx::open("jobs_p2_ptu_partial", 7).await;
            let at_1020 = fx
                .day_start
                .checked_add(SignedDuration::from_mins(10 * 60 + 20))
                .unwrap();
            let (partial, _) = fx.deployment(Some(fx.org), at_1020, true).await;
            let (disabled, _) = fx.deployment(Some(fx.org), at_1020, false).await;
            // Created after the settled day: nothing to charge yet.
            let today = fx
                .day_start
                .checked_add(SignedDuration::from_hours(24))
                .unwrap();
            let (fresh, _) = fx.deployment(Some(fx.org), today, true).await;
            let job = fx.job(1);
            let lock = lock(&fx.h).await;
            let lease = lease_of(&lock, job.name()).await;
            job.run_once(&lease).await.unwrap();

            let ops = fx.operations(partial).await;
            assert_eq!(ops.len(), 1);
            // ceil(13 h 40 min) = 14 h: 2 × 1.50 × 14.
            assert_eq!(ops[0].settled_amount, Some(dec("42.00")));
            assert_eq!(provisioned_seconds(&ops[0]), Decimal::from(14 * 3600));
            assert!(fx.operations(disabled).await.is_empty());
            assert!(fx.operations(fresh).await.is_empty());
            lock.release(&lease).await.unwrap();
            lock.close().await;
        })
        .await;
    }

    #[tokio::test]
    async fn ptu_failed_day_is_retried_by_a_later_run() {
        bounded(async {
            let fx = PtuFx::open("jobs_p2_ptu_retry", 7).await;
            // First chargeable day D = yesterday; the lookback also covers the day before it.
            let (d, _) = fx.deployment(Some(fx.org), fx.day_start, true).await;
            fx.budget(fx.org_system).await;
            let job = fx.job(2);
            let lock = lock(&fx.h).await;
            let lease = lease_of(&lock, job.name()).await;

            fx.set_team_deleted(fx.org_system, true).await;
            let failed = job.run_once(&lease).await;
            assert!(matches!(failed, Err(JobError::Job(_))), "{failed:?}");
            assert!(fx.operations(d).await.is_empty());

            // Repaired; the next day's run settles D and D + 1.
            fx.set_team_deleted(fx.org_system, false).await;
            fx.clock.advance(SignedDuration::from_hours(24));
            job.run_once(&lease).await.unwrap();
            let ops = fx.operations(d).await;
            let next = fx
                .day_start
                .checked_add(SignedDuration::from_hours(24))
                .unwrap();
            let anchors: Vec<i64> = ops.iter().map(|o| o.anchor_us).collect();
            assert_eq!(anchors, [ts_to_micros(fx.day_start), ts_to_micros(next)]);
            assert!(ops.iter().all(|o| o.settled_amount == Some(dec("72.00"))));
            assert_eq!(fx.settled(fx.org_system).await, dec("144.00"));

            // A rerun writes nothing new.
            job.run_once(&lease).await.unwrap();
            assert_eq!(fx.operations(d).await.len(), 2);
            assert_eq!(fx.settled(fx.org_system).await, dec("144.00"));
            lock.release(&lease).await.unwrap();
            lock.close().await;
        })
        .await;
    }

    #[tokio::test]
    async fn ptu_month_end_lands_in_its_own_period() {
        bounded(async {
            let fx = PtuFx::open("jobs_p2_ptu_month_end", 40).await;
            // The run happens on day 1 of this month at 00:15; it settles last month's last day.
            let first = fx
                .clock
                .now()
                .to_zoned(TimeZone::UTC)
                .date()
                .first_of_month();
            let run_at = first
                .at(0, 15, 0, 0)
                .to_zoned(TimeZone::UTC)
                .unwrap()
                .timestamp();
            fx.clock.advance(fx.clock.now().duration_until(run_at));
            let last_day = first.yesterday().unwrap();
            let last_start = last_day.to_zoned(TimeZone::UTC).unwrap().timestamp();
            let (d, _) = fx
                .deployment(
                    Some(fx.org),
                    last_start
                        .checked_sub(SignedDuration::from_hours(24))
                        .unwrap(),
                    true,
                )
                .await;
            fx.budget(fx.org_system).await;
            let job = fx.job(1);
            let lock = lock(&fx.h).await;
            let lease = lease_of(&lock, job.name()).await;
            job.run_once(&lease).await.unwrap();

            let ops = fx.operations(d).await;
            assert_eq!(ops.len(), 1);
            assert_eq!(ops[0].anchor_us, ts_to_micros(last_start));
            // `event_at` stays the transaction time (D36), after the settled day.
            assert!(
                ops[0].event_us >= ts_to_micros(first.to_zoned(TimeZone::UTC).unwrap().timestamp())
            );
            assert_eq!(
                fx.accounts(fx.org_system).await,
                vec![(last_day.first_of_month().to_string(), dec("72.00"))]
            );
            lock.release(&lease).await.unwrap();
            lock.close().await;
        })
        .await;
    }

    #[tokio::test]
    async fn ptu_anchor_outside_the_window_is_rejected() {
        bounded(async {
            // The repository accepts anchors back to yesterday only.
            let fx = PtuFx::open("jobs_p2_ptu_window", 1).await;
            let long_ago = fx
                .day_start
                .checked_sub(SignedDuration::from_hours(24 * 10))
                .unwrap();
            let (d, _) = fx.deployment(Some(fx.org), long_ago, true).await;
            let lock = lock(&fx.h).await;
            let job = fx.job(3);
            let lease = lease_of(&lock, job.name()).await;
            let failed = job.run_once(&lease).await;
            assert!(matches!(failed, Err(JobError::Job(_))), "{failed:?}");
            // Yesterday is accrued; the two days before the floor are rejected, nothing written.
            let ops = fx.operations(d).await;
            assert_eq!(ops.len(), 1);
            assert_eq!(ops[0].anchor_us, ts_to_micros(fx.day_start));
            let alerts = fx.alerts().await;
            assert_eq!(alerts.len(), 1);
            let failures = alerts[0].1["failures"].as_array().unwrap().clone();
            assert_eq!(failures.len(), 2);
            assert!(failures.iter().all(|f| {
                f["error"]
                    .as_str()
                    .unwrap()
                    .contains("outside the accrual window")
            }));

            // An anchor after the database clock (a clock running days ahead) is rejected too.
            fx.clock.advance(SignedDuration::from_hours(24 * 3));
            let ahead = fx.job(1).run_once(&lease).await;
            assert!(matches!(ahead, Err(JobError::Job(_))), "{ahead:?}");
            assert_eq!(fx.operations(d).await.len(), 1);
            lock.release(&lease).await.unwrap();
            lock.close().await;
        })
        .await;
    }

    #[tokio::test]
    async fn ptu_failure_emits_failed_tracking_spend() {
        bounded(async {
            let cap = SpanCapture::install();
            let fx = PtuFx::open("jobs_p2_ptu_failure", 7).await;
            let before = fx
                .day_start
                .checked_sub(SignedDuration::from_hours(24))
                .unwrap();
            let (lost, _) = fx.deployment(Some(fx.org), before, true).await;
            let (global, _) = fx.deployment(None, before, true).await;
            // The organization's system team is gone.
            fx.set_team_deleted(fx.org_system, true).await;
            let job = fx.job(1);
            let lock = lock(&fx.h).await;
            let lease = lease_of(&lock, job.name()).await;

            let failed = job.run_once(&lease).await;
            assert!(
                matches!(&failed, Err(JobError::Job(why)) if why.starts_with("ptu_fixed_cost_failed")),
                "{failed:?}"
            );
            assert!(fx.operations(lost).await.is_empty());
            // The other deployment is still charged.
            assert_eq!(fx.operations(global).await.len(), 1);
            let alerts = fx.alerts().await;
            assert_eq!(alerts.len(), 1);
            let (dedup, meta) = &alerts[0];
            let hour = sqlx::query_scalar!(
                r#"SELECT to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24') AS "h!""#
            )
            .fetch_one(&fx.h.pool)
            .await
            .unwrap();
            assert_eq!(dedup, &format!("failed_tracking_spend:ptu_accrual:{hour}"));
            assert_eq!(meta["reason"], "ptu_accrual");
            assert_eq!(meta["affected"], 1);
            assert_eq!(meta["providers"], json!(["azure"]));
            assert!(meta["oldest_age_s"].as_i64().unwrap() >= 24 * 3600);
            let failure = &meta["failures"][0];
            assert_eq!(failure["deployment"], json!(lost.to_string()));
            assert_eq!(failure["provider"], "azure");
            assert_eq!(
                failure["day"],
                json!(fx.day_start.to_zoned(TimeZone::UTC).date().to_string())
            );
            assert_eq!(failure["error"], "system team missing");
            assert_eq!(
                statement_counts(&cap, "billing.ptu_failure_txn"),
                vec![counted(3, 0)]
            );

            // A rerun in the same hour fails again but does not repeat the alert.
            let again = job.run_once(&lease).await;
            assert!(matches!(again, Err(JobError::Job(_))), "{again:?}");
            assert_eq!(fx.alerts().await.len(), 1);

            // A deposed leader writes no alert.
            lock.release(&lease).await.unwrap();
            let current = lease_of(&lock, job.name()).await;
            let fenced = job.run_once(&lease).await;
            assert!(matches!(fenced, Err(JobError::Fenced { .. })), "{fenced:?}");
            lock.release(&current).await.unwrap();
            lock.close().await;
        })
        .await;
    }
}
