//! End-user identification, the separate `resolve_end_user` transaction, the cap and the cache
//! (design §6.1, §8.2, §11 EndUser row; plan Task 20, D15, D16, R1, R5).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use litellm_app::SystemClock;
use litellm_app::UlidGen;
use litellm_app::config::{ReloadConfig, Reloader};
use litellm_app::end_users::{
    EndUserCache, EndUserInvalidation, EndUserResolution, effective_policy,
};
use litellm_domain::admission::end_user::RequestIdentities;
use litellm_domain::billing::{ChargePolicy, OperationRole, SettlementContract, Slot, UsageOrigin};
use litellm_domain::cost::bound::UpperBound;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{
    ApiKeyId, CatalogVersionId, EndUserRef, EventId, ModelGroupId, OrgId, RequestId, TeamId,
};
use litellm_domain::limits::{
    Budget, BudgetPeriod, LimitPolicy, LimitScope, RateLimits, ScopeKind,
};
use litellm_domain::money::Money;
use litellm_domain::resource::ResourceRef;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::end_users::PgEndUserRepo;
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_infra_redis::limiter::keys::ScopeKeys;
use litellm_infra_redis::{KeySpace, RedisLimiter};
use litellm_ports::billing::{
    AdmissionBatch, AdmitError, Attribution, BillingRepo, BudgetScope, OperationKey, OperationSpec,
    PeriodAnchor,
};
use litellm_ports::config::{OrgConfig, SnapshotSource, TeamRow};
use litellm_ports::end_users::{EndUserError, EndUserNotification, EndUserRepo, EndUserRow};
use litellm_ports::limits::{AdmitOutcome, AdmitRequest, RateLimiter, ScopeRequest};
use litellm_ports::tenancy::{AuditActorKind, AuditEntry, LimitTarget, TenancyRepo};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::redis::TestRedis;
use litellm_test_suite::spans::SpanCapture;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use sqlx::PgPool;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::infra_postgres::billing::activate_embedded_catalog;
use crate::infra_redis::limiter::connect;
use crate::support::bounded;

const TTL: Duration = Duration::from_secs(60);

struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
    repo: PgEndUserRepo,
    tenant: FixtureIds,
}

async fn env(case: &str, admission: u32) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: PoolSizes {
            admission,
            ..test_pool_sizes()
        },
        acquire_timeout: Duration::from_secs(30),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-end-users".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let tenant = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    let repo = PgEndUserRepo::new(&pools, Arc::new(UlidGen));
    Env {
        db,
        pool,
        pools,
        repo,
        tenant,
    }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
        drop(self.db);
    }

    fn org(&self) -> OrgId {
        OrgId::new(self.tenant.org)
    }

    fn cache(&self) -> EndUserCache<PgEndUserRepo> {
        EndUserCache::new(self.repo.clone(), TTL, 1_000)
    }

    /// The fixture organization and team as the configuration snapshot holds them.
    async fn config(&self) -> (OrgConfig, TeamRow) {
        let source = PgSnapshotSource::new(
            &self.pools,
            SecretValue::new(self.db.url()),
            "litellm-test-end-users-listen".to_owned(),
        );
        let mut full = source.load_full().await.unwrap();
        let org = full.orgs.remove(&self.org()).unwrap();
        let team = org
            .teams
            .iter()
            .find(|t| t.id == TeamId::new(self.tenant.team))
            .unwrap()
            .clone();
        (org, team)
    }

    async fn set_org(&self, cap: i32, auto_create: bool, default: Option<&LimitPolicy>) {
        let default = default.map(|p| serde_json::to_value(p).unwrap());
        sqlx::query!(
            "UPDATE organizations
                SET end_user_cap = $2, end_user_auto_create = $3, end_user_default_policy = $4
              WHERE id = $1",
            to_uuid(self.tenant.org),
            cap,
            auto_create,
            default
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn end_user_rows(&self) -> i64 {
        sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM end_users WHERE org_id = $1"#,
            to_uuid(self.tenant.org)
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    async fn used(&self) -> i32 {
        sqlx::query_scalar!(
            "SELECT used FROM org_end_user_quota WHERE org_id = $1",
            to_uuid(self.tenant.org)
        )
        .fetch_one(&self.pool)
        .await
        .unwrap()
    }

    /// `(org_id, dedup_key)` of every `end_user_capacity` outbox row.
    async fn capacity_alerts(&self) -> Vec<(Option<sqlx::types::Uuid>, Option<String>)> {
        sqlx::query!("SELECT org_id, dedup_key FROM event_outbox WHERE kind = 'end_user_capacity'")
            .fetch_all(&self.pool)
            .await
            .unwrap()
            .into_iter()
            .map(|r| (r.org_id, r.dedup_key))
            .collect()
    }
}

/// An audit entry of the fixture user.
fn audit(e: &Env) -> AuditEntry {
    AuditEntry {
        id: EventId::new(Ulid::new()),
        actor_kind: AuditActorKind::User,
        actor_id: e.tenant.user.to_string(),
    }
}

fn ext(s: &str) -> EndUserRef {
    EndUserRef::new(s).unwrap()
}

fn body_user(user: &str) -> RequestIdentities {
    RequestIdentities {
        header: None,
        body_user: Some(user.to_owned()),
        anthropic_user_id: None,
        safety_identifier: None,
    }
}

fn known(r: EndUserResolution) -> EndUserRow {
    match r {
        EndUserResolution::Known(row) => Arc::unwrap_or_clone(row),
        EndUserResolution::None => panic!("expected an end user"),
    }
}

fn monthly_budget(hard: i64) -> LimitPolicy {
    LimitPolicy {
        budget: Some(Budget {
            hard_limit: Some(Money::new(Decimal::from(hard))),
            soft_limit: None,
            period: BudgetPeriod::Month,
        }),
        ..LimitPolicy::default()
    }
}

/// A one-operation admission of the fixture tenant attributed to `end_user`, with the end
/// user's effective budget (D15-a) as the only budget scope.
fn admission(
    e: &Env,
    catalog: sqlx::types::Uuid,
    org: &OrgConfig,
    end_user: &EndUserRow,
) -> AdmissionBatch {
    let request = RequestId::from_ulid(Ulid::new());
    let effective = effective_policy(end_user, &org.org);
    let budget = effective.policy.and_then(|p| p.budget).unwrap();
    AdmissionBatch {
        effects: Vec::new(),
        request_id: request,
        anchor: PeriodAnchor::Transaction,
        attribution: Attribution {
            org: e.org(),
            team: TeamId::new(e.tenant.team),
            project: None,
            key: Some(ApiKeyId::new(e.tenant.key)),
            user: None,
            membership: None,
            end_user: Some(end_user.id),
            tags: Vec::new(),
        },
        budgets: vec![BudgetScope {
            scope: LimitScope::owner(ScopeKind::EndUser, end_user.id.to_string()),
            budget,
            policy_version: effective.version,
        }],
        ops: vec![OperationSpec {
            priced_at: jiff::Timestamp::UNIX_EPOCH,
            key: OperationKey {
                request_id: request,
                attempt_index: 0,
                part_index: 0,
                slot: Slot::PRIMARY,
            },
            role: OperationRole::Primary,
            parent: None,
            origin: UsageOrigin::User,
            resource: ResourceRef::ModelGroup(ModelGroupId::new(Ulid::new())),
            deployment: None,
            provider: Some("openai".to_owned()),
            captured_model: None,
            server: None,
            contract: SettlementContract::Metered,
            charge: ChargePolicy::Billable,
            bound: UpperBound {
                amount: Money::new(Decimal::ONE),
                units: BTreeMap::new(),
                price_version: PriceVersion {
                    catalog: CatalogVersionId::new(from_uuid(catalog)),
                    overrides: OverridesRevision(0),
                },
            },
        }],
    }
}

fn billing(e: &Env) -> PgBillingRepo {
    PgBillingRepo::new(
        &e.pools,
        BillingConfig {
            lease_ttl: Duration::from_secs(600),
            accrual_lookback_days: 7,
        },
        Arc::new(UlidGen),
    )
}

#[tokio::test]
async fn known_user_is_one_unlocked_read() {
    bounded(async {
        let e = env("end_users_known", 2).await;
        let existing = e.repo.resolve_end_user(e.org(), &ext("u1")).await.unwrap();
        let (org, team) = e.config().await;
        let cache = e.cache();

        let cap = SpanCapture::install();
        let first = known(
            cache
                .resolve(&org, &team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        assert_eq!(first, existing);
        assert_eq!(cap.closed("end_users.get").len(), 1);
        assert!(cap.closed("end_users.resolve_txn").is_empty());

        let second = known(
            cache
                .resolve(&org, &team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        assert_eq!(second, existing);
        assert_eq!(
            cap.closed("end_users.get").len(),
            1,
            "a cached user reads nothing"
        );
        assert!(cap.closed("end_users.resolve_txn").is_empty());
        assert_eq!(e.used().await, 1);
        drop(cap);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn unknown_user_is_created_before_admission() {
    bounded(async {
        let e = env("end_users_before_admission", 2).await;
        let catalog = activate_embedded_catalog(&e.db).await;
        e.set_org(100_000, true, Some(&monthly_budget(100))).await;
        let (org, team) = e.config().await;
        let cache = e.cache();

        let cap = SpanCapture::install();
        let row = known(
            cache
                .resolve(&org, &team, None, &body_user("new-user"))
                .await
                .unwrap(),
        );
        assert_eq!(row.org, e.org());
        assert_eq!(row.external_id, ext("new-user"));
        assert_eq!(row.policy, None, "inherits the org default (D15-a)");
        assert_eq!(
            effective_policy(&row, &org.org).policy,
            Some(&monthly_budget(100))
        );
        assert!(!row.blocked);
        assert_eq!(e.end_user_rows().await, 1);
        assert_eq!(e.used().await, 1);
        let resolved = cap.closed("end_users.resolve_txn");
        assert_eq!(resolved.len(), 1);
        assert_eq!(
            resolved[0]["db.statements"], "2",
            "BEGIN + the insert-or-count CTE"
        );

        // Redis step 3 keys the end_user scope by the real id.
        let redis = TestRedis::new("end_users_before_admission").unwrap();
        let limiter = RedisLimiter::new(
            connect(&redis).await,
            KeySpace::new(redis.prefix()),
            Duration::from_secs(30),
        );
        let scope = LimitScope::owner(ScopeKind::EndUser, row.id.to_string());
        let outcome = limiter
            .admit(&AdmitRequest {
                request_token: Ulid::new().to_string(),
                scopes: vec![ScopeRequest {
                    scope: scope.clone(),
                    limits: RateLimits {
                        rpm: Some(10),
                        ..RateLimits::default()
                    },
                    rpm_cost: 1,
                    tpm_cost: 0,
                    take_permit: false,
                    priority: None,
                }],
                precheck_only: false,
                upstream_pressure: false,
            })
            .await
            .unwrap();
        assert!(matches!(outcome, AdmitOutcome::Admitted(_)), "{outcome:?}");
        let rpm_key = ScopeKeys::new(&KeySpace::new(redis.prefix()), &scope).rpm;
        assert!(rpm_key.contains(&row.id.to_string()), "{rpm_key}");
        let mut conn = redis.connection().await.unwrap();
        let exists: i64 = redis::cmd("EXISTS")
            .arg(&rpm_key)
            .query_async(&mut conn)
            .await
            .unwrap();
        assert_eq!(exists, 1);

        // The PG admission carries the same id and writes no end-user statement (R1).
        let admitted = billing(&e)
            .admit(admission(&e, catalog, &org, &row))
            .await
            .unwrap();
        let admit = cap.closed("billing.admit_txn");
        assert_eq!(admit.len(), 1);
        assert_eq!(admit[0]["db.statements"], "5");
        assert_eq!(e.end_user_rows().await, 1);
        assert_eq!(e.used().await, 1);
        let op = to_uuid(admitted.ops[0].id.ulid());
        let stored = sqlx::query_scalar!(
            "SELECT end_user_id FROM billing_operations WHERE id = $1",
            op
        )
        .fetch_one(&e.pool)
        .await
        .unwrap();
        assert_eq!(stored, Some(to_uuid(row.id.ulid())));
        let accounts = sqlx::query_scalar!(
            "SELECT scope_id FROM budget_accounts WHERE scope_kind = 'end_user'"
        )
        .fetch_all(&e.pool)
        .await
        .unwrap();
        assert_eq!(accounts, vec![row.id.to_string()]);
        drop(cap);
        e.close().await;
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial_test::serial(pg_heavy)]
async fn concurrent_unknown_users_respect_cap() {
    bounded(async {
        let e = Arc::new(env("end_users_cap_race", 8).await);
        e.set_org(10, true, None).await;
        for i in 0..9 {
            e.repo
                .resolve_end_user(e.org(), &ext(&format!("existing-{i}")))
                .await
                .unwrap();
        }
        assert_eq!(e.used().await, 9);

        let tasks: Vec<_> = (0..32)
            .map(|i| {
                let e = Arc::clone(&e);
                tokio::spawn(async move {
                    e.repo
                        .resolve_end_user(e.org(), &ext(&format!("new-{i}")))
                        .await
                })
            })
            .collect();
        let mut created = Vec::new();
        let mut rejected = 0;
        for task in tasks {
            match task.await.unwrap() {
                Ok(row) => created.push(row),
                Err(EndUserError::CapacityExceeded) => rejected += 1,
                Err(other) => panic!("unexpected error {other:?}"),
            }
        }
        assert_eq!(created.len(), 1);
        assert_eq!(rejected, 31);
        assert_eq!(e.used().await, 10);
        assert_eq!(e.end_user_rows().await, 10);
        let alerts = e.capacity_alerts().await;
        assert_eq!(alerts.len(), 1, "one alert per org and hour: {alerts:?}");
        assert_eq!(alerts[0].0, Some(to_uuid(e.tenant.org)));
        let key = alerts[0].1.clone().unwrap();
        assert!(
            key.starts_with(&format!("end_user_capacity:{}:", e.org())),
            "{key}"
        );

        // An existing end user still resolves at the cap, through both paths.
        let again = e
            .repo
            .resolve_end_user(e.org(), &ext("existing-3"))
            .await
            .unwrap();
        assert_eq!(again.external_id, ext("existing-3"));
        let (org, team) = e.config().await;
        let cache = e.cache();
        let row = known(
            cache
                .resolve(&org, &team, None, &body_user("existing-4"))
                .await
                .unwrap(),
        );
        assert_eq!(row.external_id, ext("existing-4"));
        assert_eq!(
            cache
                .resolve(&org, &team, None, &body_user("one-too-many"))
                .await,
            Err(EndUserError::CapacityExceeded)
        );
        assert_eq!(e.used().await, 10);
        assert_eq!(e.capacity_alerts().await.len(), 1);
        match Arc::try_unwrap(e) {
            Ok(e) => e.close().await,
            Err(_) => panic!("environment still shared"),
        }
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[serial_test::serial(pg_heavy)]
async fn same_identity_never_takes_two_slots() {
    bounded(async {
        let e = Arc::new(env("end_users_same_identity", 8).await);
        let tasks: Vec<_> = (0..16)
            .map(|_| {
                let e = Arc::clone(&e);
                tokio::spawn(async move { e.repo.resolve_end_user(e.org(), &ext("shared")).await })
            })
            .collect();
        let mut ids = Vec::new();
        for task in tasks {
            ids.push(task.await.unwrap().unwrap().id);
        }
        assert_eq!(ids.len(), 16);
        assert!(ids.iter().all(|id| *id == ids[0]), "{ids:?}");
        assert_eq!(e.end_user_rows().await, 1);
        assert_eq!(e.used().await, 1);
        match Arc::try_unwrap(e) {
            Ok(e) => e.close().await,
            Err(_) => panic!("environment still shared"),
        }
    })
    .await;
}

#[tokio::test]
async fn default_zero_budget_never_reaches_upstream() {
    bounded(async {
        let e = env("end_users_zero_budget", 2).await;
        let catalog = activate_embedded_catalog(&e.db).await;
        e.set_org(100_000, true, Some(&monthly_budget(0))).await;
        let (org, team) = e.config().await;
        let row = known(
            e.cache()
                .resolve(&org, &team, None, &body_user("zero"))
                .await
                .unwrap(),
        );
        let scope = LimitScope::owner(ScopeKind::EndUser, row.id.to_string());
        match billing(&e).admit(admission(&e, catalog, &org, &row)).await {
            Err(AdmitError::BudgetExceeded { scope: s, .. }) => assert_eq!(s, scope),
            other => panic!("expected BudgetExceeded, got {other:?}"),
        }
        let operations = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations WHERE state = 'dispatched'"#
        )
        .fetch_one(&e.pool)
        .await
        .unwrap();
        assert_eq!(operations, 0);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn auto_create_disabled_is_403() {
    bounded(async {
        let e = env("end_users_auto_create_off", 2).await;
        let existing = e
            .repo
            .resolve_end_user(e.org(), &ext("known"))
            .await
            .unwrap();
        e.set_org(100_000, false, None).await;
        let (org, team) = e.config().await;
        let cache = e.cache();
        assert_eq!(
            cache
                .resolve(&org, &team, None, &body_user("stranger"))
                .await,
            Err(EndUserError::AutoCreateDisabled)
        );
        let row = known(
            cache
                .resolve(&org, &team, None, &body_user("known"))
                .await
                .unwrap(),
        );
        assert_eq!(row, existing, "an existing end user still resolves");
        assert_eq!(e.end_user_rows().await, 1);
        assert_eq!(e.used().await, 1);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn metadata_user_id_ignored_by_default() {
    bounded(async {
        let e = env("end_users_metadata_ignored", 2).await;
        let (org, team) = e.config().await;
        let ids = RequestIdentities {
            header: None,
            body_user: None,
            anthropic_user_id: Some("session-123".to_owned()),
            safety_identifier: None,
        };
        assert_eq!(
            e.cache().resolve(&org, &team, None, &ids).await,
            Ok(EndUserResolution::None)
        );
        assert_eq!(e.end_user_rows().await, 0);
        e.close().await;
    })
    .await;
}

/// Resolves `u1` until `done` holds for the row; fails after 1 s.
async fn wait_until(
    cache: &EndUserCache<PgEndUserRepo>,
    org: &OrgConfig,
    team: &TeamRow,
    done: impl Fn(&EndUserRow) -> bool,
) -> EndUserRow {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    loop {
        let row = known(
            cache
                .resolve(org, team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        if done(&row) {
            return row;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the cache still served {row:?} after 1 s"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn policy_change_evicts_cache() {
    bounded(async {
        let e = env("end_users_block_evicts", 2).await;
        let source = PgSnapshotSource::new(
            &e.pools,
            SecretValue::new(e.db.url()),
            format!("litellm-test-end-users-listen-{}", Ulid::new()),
        );
        let (mut reloader, _handle) = Reloader::new(
            source,
            PgCatalogStore::new(&e.pools, Arc::new(UlidGen)),
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        reloader.start().await.unwrap();
        let cache = Arc::new(e.cache());
        let token = CancellationToken::new();
        let follower = {
            let cache = Arc::clone(&cache);
            let feed = reloader.end_user_invalidations();
            let token = token.clone();
            tokio::spawn(async move { cache.follow(feed, token).await })
        };
        let task = tokio::spawn(reloader.run(token.clone()));

        let (org, team) = e.config().await;
        let row = known(
            cache
                .resolve(&org, &team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        assert!(!row.blocked);
        e.repo
            .block(&audit(&e), e.org(), &ext("u1"), true)
            .await
            .unwrap();

        let blocked = wait_until(&cache, &org, &team, |r| r.blocked).await;
        assert_eq!(blocked.id, row.id);
        assert_eq!(blocked.version, row.version + 1);

        // The block is audited in its transaction; blocking again writes nothing.
        e.repo
            .block(&audit(&e), e.org(), &ext("u1"), true)
            .await
            .unwrap();
        let audited = sqlx::query!(
            r#"SELECT a.action, a.target_id, a.org_id, count(o.event_id) AS "events!"
                 FROM audit_log a LEFT JOIN event_outbox o
                   ON o.event_id = a.id AND o.kind = 'admin_audit'
                WHERE a.target_kind = 'end_user'
                GROUP BY a.id, a.action, a.target_id, a.org_id"#
        )
        .fetch_all(&e.pool)
        .await
        .unwrap();
        assert_eq!(audited.len(), 1);
        assert_eq!(audited[0].action, "end_user.block");
        assert_eq!(audited[0].target_id, row.id.to_string());
        assert_eq!(audited[0].org_id, Some(to_uuid(e.tenant.org)));
        assert_eq!(audited[0].events, 1);
        assert_eq!(
            e.repo
                .block(&audit(&e), e.org(), &ext("nobody"), true)
                .await,
            Err(EndUserError::NotFound)
        );

        // The limit-policy write of the tenancy use case notifies in its transaction as well.
        let revision = sqlx::query_scalar!(
            "SELECT revision FROM config_revision WHERE org_id = $1",
            to_uuid(e.tenant.org)
        )
        .fetch_one(&e.pool)
        .await
        .unwrap();
        let version = PgTenancyRepo::new(&e.pools)
            .set_limit_policy(
                &audit(&e),
                LimitTarget::EndUser(row.id),
                Some(&monthly_budget(5)),
                blocked.version,
            )
            .await
            .unwrap();
        let limited = wait_until(&cache, &org, &team, |r| r.policy.is_some()).await;
        assert_eq!(limited.policy, Some(monthly_budget(5)));
        assert_eq!(limited.version, version);
        let after = sqlx::query_scalar!(
            "SELECT revision FROM config_revision WHERE org_id = $1",
            to_uuid(e.tenant.org)
        )
        .fetch_one(&e.pool)
        .await
        .unwrap();
        assert_eq!(after, revision, "end users never bump the configuration");

        token.cancel();
        task.await.unwrap();
        follower.await.unwrap();
        e.close().await;
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial_test::serial(pg_heavy)]
async fn deleted_or_missing_org_is_not_found() {
    bounded(async {
        let e = env("end_users_org_gone", 2).await;
        assert_eq!(
            e.repo
                .resolve_end_user(OrgId::new(Ulid::new()), &ext("u1"))
                .await,
            Err(EndUserError::NotFound)
        );

        // A deletion holds the organization row; the resolve waits on it, re-checks the row
        // after the deletion commits, and creates nothing.
        let org = to_uuid(e.tenant.org);
        let mut deletion = e.pool.begin().await.unwrap();
        sqlx::query_scalar!("SELECT id FROM organizations WHERE id = $1 FOR UPDATE", org)
            .fetch_one(&mut *deletion)
            .await
            .unwrap();
        let resolving = {
            let repo = e.repo.clone();
            let org = e.org();
            tokio::spawn(async move { repo.resolve_end_user(org, &ext("u1")).await })
        };
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let waiting = sqlx::query_scalar!(
                r#"SELECT count(*) AS "n!" FROM pg_stat_activity
                    WHERE datname = current_database() AND wait_event_type = 'Lock'
                      AND application_name = 'litellm-test-end-users'"#
            )
            .fetch_one(&e.pool)
            .await
            .unwrap();
            if waiting == 1 {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "resolve never waited"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        sqlx::query!(
            "UPDATE organizations SET deleted_at = now() WHERE id = $1",
            org
        )
        .execute(&mut *deletion)
        .await
        .unwrap();
        deletion.commit().await.unwrap();
        assert_eq!(resolving.await.unwrap(), Err(EndUserError::NotFound));
        assert_eq!(e.end_user_rows().await, 0);
        assert_eq!(e.used().await, 0);
        assert_eq!(
            e.repo.resolve_end_user(e.org(), &ext("u2")).await,
            Err(EndUserError::NotFound)
        );
        assert_eq!(e.end_user_rows().await, 0);
        assert_eq!(e.used().await, 0);
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn follow_clears_on_lag_and_on_close() {
    bounded(async {
        let e = env("end_users_follow", 2).await;
        let (org, team) = e.config().await;
        let cache = e.cache();
        let cap = SpanCapture::install();
        known(
            cache
                .resolve(&org, &team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        known(
            cache
                .resolve(&org, &team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        assert_eq!(cap.closed("end_users.get").len(), 1);

        // Two evictions of other users into a one-slot channel: the follower lags.
        let (feed, rx) = tokio::sync::broadcast::channel(1);
        for other in ["other-1", "other-2"] {
            feed.send(EndUserInvalidation::Evict(EndUserNotification {
                org: e.org(),
                external_id: ext(other),
            }))
            .unwrap();
        }
        let driver = async {
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while cap.closed("end_users.get").len() < 2 {
                assert!(tokio::time::Instant::now() < deadline, "lag never cleared");
                known(
                    cache
                        .resolve(&org, &team, None, &body_user("u1"))
                        .await
                        .unwrap(),
                );
                tokio::task::yield_now().await;
            }
            drop(feed);
        };
        tokio::join!(cache.follow(rx, CancellationToken::new()), driver);
        assert_eq!(cap.closed("end_users.get").len(), 2, "lagging cleared once");

        // The feed closed: the follower cleared before returning.
        known(
            cache
                .resolve(&org, &team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        assert_eq!(cap.closed("end_users.get").len(), 3);
        drop(cap);
        e.close().await;
    })
    .await;
}

/// Lets a test run an eviction while a lookup is between its read and its cache insert.
struct Racing {
    inner: PgEndUserRepo,
    gets: Arc<AtomicUsize>,
    hook: Mutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>,
}

impl EndUserRepo for Racing {
    async fn get(&self, org: OrgId, ext: &EndUserRef) -> Result<Option<EndUserRow>, EndUserError> {
        let found = self.inner.get(org, ext).await;
        self.gets.fetch_add(1, Ordering::SeqCst);
        let hook = self.hook.lock().unwrap().take();
        if let Some((reached, resume)) = hook {
            reached.send(()).unwrap();
            resume.await.unwrap();
        }
        found
    }

    async fn resolve_end_user(
        &self,
        org: OrgId,
        ext: &EndUserRef,
    ) -> Result<EndUserRow, EndUserError> {
        self.inner.resolve_end_user(org, ext).await
    }

    async fn block(
        &self,
        audit: &AuditEntry,
        org: OrgId,
        ext: &EndUserRef,
        blocked: bool,
    ) -> Result<(), EndUserError> {
        self.inner.block(audit, org, ext, blocked).await
    }
}

#[tokio::test]
async fn eviction_racing_a_lookup_is_not_cached() {
    bounded(async {
        let e = env("end_users_evict_race", 2).await;
        e.repo.resolve_end_user(e.org(), &ext("u1")).await.unwrap();
        let (org, team) = e.config().await;
        let gets = Arc::new(AtomicUsize::new(0));
        let (reached_tx, reached_rx) = oneshot::channel();
        let (resume_tx, resume_rx) = oneshot::channel();
        let cache = EndUserCache::new(
            Racing {
                inner: e.repo.clone(),
                gets: Arc::clone(&gets),
                hook: Mutex::new(Some((reached_tx, resume_rx))),
            },
            TTL,
            1_000,
        );
        let evicting = async {
            reached_rx.await.unwrap();
            cache
                .evict(&EndUserNotification {
                    org: e.org(),
                    external_id: ext("u1"),
                })
                .await;
            resume_tx.send(()).unwrap();
        };
        let u1 = body_user("u1");
        let (resolved, ()) = tokio::join!(cache.resolve(&org, &team, None, &u1), evicting);
        known(resolved.unwrap());
        assert_eq!(gets.load(Ordering::SeqCst), 1);
        known(
            cache
                .resolve(&org, &team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        assert_eq!(
            gets.load(Ordering::SeqCst),
            2,
            "the raced entry was dropped"
        );
        known(
            cache
                .resolve(&org, &team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        assert_eq!(
            gets.load(Ordering::SeqCst),
            2,
            "cached by the unraced lookup"
        );
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_default_reaches_inheriting_users() {
    bounded(async {
        let e = env("end_users_inherit", 2).await;
        e.set_org(100_000, true, Some(&monthly_budget(10))).await;
        let inheriting = e
            .repo
            .resolve_end_user(e.org(), &ext("inherit"))
            .await
            .unwrap();
        let explicit = e
            .repo
            .resolve_end_user(e.org(), &ext("explicit"))
            .await
            .unwrap();
        PgTenancyRepo::new(&e.pools)
            .set_limit_policy(
                &audit(&e),
                LimitTarget::EndUser(explicit.id),
                Some(&monthly_budget(7)),
                explicit.version,
            )
            .await
            .unwrap();
        let (org, _) = e.config().await;
        let explicit = e
            .repo
            .get(e.org(), &ext("explicit"))
            .await
            .unwrap()
            .unwrap();
        let before = effective_policy(&inheriting, &org.org);
        assert_eq!(before.policy, Some(&monthly_budget(10)));
        assert_eq!(before.version, inheriting.version + org.org.version);
        assert_eq!(
            effective_policy(&explicit, &org.org).policy,
            Some(&monthly_budget(7))
        );

        sqlx::query!(
            "UPDATE organizations SET end_user_default_policy = $2, version = version + 1
              WHERE id = $1",
            to_uuid(e.tenant.org),
            serde_json::to_value(monthly_budget(20)).unwrap()
        )
        .execute(&e.pool)
        .await
        .unwrap();
        let (org, _) = e.config().await;
        let inheriting = e.repo.get(e.org(), &ext("inherit")).await.unwrap().unwrap();
        let after = effective_policy(&inheriting, &org.org);
        assert_eq!(inheriting.policy, None);
        assert_eq!(after.policy, Some(&monthly_budget(20)));
        assert!(
            after.version > before.version,
            "the copies are refreshed on admission"
        );
        assert_eq!(
            effective_policy(&explicit, &org.org).policy,
            Some(&monthly_budget(7)),
            "an explicit policy is kept"
        );
        e.close().await;
    })
    .await;
}

/// E-T20-5: once the organization is full, further unknown identities are refused from the
/// at-capacity cache without the resolve transaction; known identities still resolve, and a
/// changed organization row (a raised cap bumps its version) is judged afresh.
#[tokio::test]
async fn full_org_skips_the_resolve_transaction() {
    bounded(async {
        let e = env("end_users_full_cache", 2).await;
        e.set_org(1, true, None).await;
        let (org, team) = e.config().await;
        let cache = e.cache();
        let first = known(
            cache
                .resolve(&org, &team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        let cap = SpanCapture::install();
        for (user, resolves) in [("u2", 1), ("u3", 1)] {
            let refused = cache
                .resolve(&org, &team, None, &body_user(user))
                .await
                .unwrap_err();
            assert_eq!(refused, EndUserError::CapacityExceeded, "{user}");
            assert_eq!(
                cap.closed("end_users.resolve_txn").len(),
                resolves,
                "{user}"
            );
        }
        let again = known(
            cache
                .resolve(&org, &team, None, &body_user("u1"))
                .await
                .unwrap(),
        );
        assert_eq!(again, first);
        sqlx::query!(
            "UPDATE organizations SET end_user_cap = 2, version = version + 1 WHERE id = $1",
            to_uuid(e.tenant.org)
        )
        .execute(&e.pool)
        .await
        .unwrap();
        let (org, team) = e.config().await;
        known(
            cache
                .resolve(&org, &team, None, &body_user("u3"))
                .await
                .unwrap(),
        );
        assert_eq!(cap.closed("end_users.resolve_txn").len(), 2);
        assert_eq!(e.used().await, 2);
        drop(cap);
        e.close().await;
    })
    .await;
}
