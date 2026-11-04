//! The behaviour differences of design appendix A.3.3.1 (plan Task 18): one case per `D-*` row
//! P2 can cover, named after the row (`d_w1` is D-W1), so the appendix status column can link
//! them. Limiter rows run on the shared Redis under the case prefix; budget, ledger, model-group
//! and team settings come from a fresh PostgreSQL database. Each case asserts the "新期望" column;
//! comments name the old (v1 / v3) behaviour it departs from.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use futures_util::future::join_all;
use litellm_app::admission::degrade::LocalLimiter;
use litellm_app::billing::{Pricing, settle_item_partial};
use litellm_domain::admission::headers::{RateLimitHeaders, render};
use litellm_domain::admission::priority::{
    CapacityDim, DEFAULT_CLASS, DeploymentCapacity, GroupAdmission, class_limit, effective_class,
    group_capacity, normalize_shares, ptu_capacity, ptu_share_check,
};
use litellm_domain::billing::{
    BillingOpState, PartialEvidence, PartialReason, SafetyFactor, partial_usage,
};
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::bound::{
    BoundInputs, BoundUnit, Unboundable, output_cap, unit_upper_bound,
};
use litellm_domain::ids::{InstanceId, ModelGroupId, OrgId, TeamId};
use litellm_domain::limits::{
    Budget, BudgetPeriod, LimitScope, RateLimits, ScopeKind, TpmBasis, period_start,
};
use litellm_domain::money::Quantity;
use litellm_domain::ratelimit::{self, InputTokens, SettleTarget};
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_redis::limiter::keys::{ScopeKeys, iterations_key};
use litellm_infra_redis::{KeySpace, RedisLimiter};
use litellm_ports::billing::{AdmitError, BillingRepo, BudgetScope, SettleOutcome};
use litellm_ports::config::{ConfigSnapshotData, DeploymentRow, SnapshotSource, TeamRow};
use litellm_ports::limits::{
    AdmitOutcome, AdmitRequest, ConcurrencyLimiter, LimitKind, LimiterError, PriorityCheck,
    RateLimiter, ScopeRequest,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::redis::{TestRedis, kill_client};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use redis::aio::MultiplexedConnection;
use rust_decimal::Decimal;
use sqlx::PgPool;
use tokio::sync::watch;
use ulid::Ulid;

use super::limiter::{
    PERMIT_TTL, ScopeState, WINDOW_MS, away_from_window_end, connect, exists, get_u64, granted,
    key_scope, limiter, permits, rates, redis_now_ms, request, scope_req, scope_state, utc_day,
    wait_until_elapsed, window,
};
use crate::infra_postgres::billing::{Ledger, dec, gpt4o, llm_detail, money, monthly, settle_item};
use crate::support::bounded;

fn rejected_kind(outcome: &AdmitOutcome) -> Option<LimitKind> {
    match outcome {
        AdmitOutcome::Rejected { kind, .. } => Some(*kind),
        AdmitOutcome::Admitted(_) => None,
    }
}

fn group_scope(group: ModelGroupId) -> LimitScope {
    LimitScope::owner(ScopeKind::ModelGroup, group.to_string())
}

/// D-W1: rpm 10, ten requests at second 59 of window 0, ten more at second 1 of window 1.
/// v1 resets at the minute boundary and admits all of them; the sliding estimate still holds
/// about `10 x (1 - 1/60)`, so the first of the second batch is already rejected.
///
/// Bounded like the PG cases, but by 90 s rather than `bounded`'s 45 s: reaching second 59 of
/// a real Redis window can itself take up to a minute.
#[tokio::test]
async fn d_w1() {
    tokio::time::timeout(Duration::from_secs(90), async {
        let t = TestRedis::new("diff_d_w1").unwrap();
        let limiter = limiter(&t, PERMIT_TTL).await;
        let mut raw = t.connection().await.unwrap();
        let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
        let one = || {
            request(vec![scope_req(
                key_scope("k1"),
                rates(Some(10), None, None, None),
                0,
                false,
            )])
        };

        wait_until_elapsed(&mut raw, 59_000, 59_400).await;
        let first = redis_now_ms(&mut raw).await / WINDOW_MS;
        for _ in 0..10 {
            granted(limiter.admit(&one()).await.unwrap());
        }
        wait_until_elapsed(&mut raw, 1_000, 1_400).await;
        let mut second = Vec::new();
        for _ in 0..10 {
            second.push(limiter.admit(&one()).await.unwrap());
        }
        let after = redis_now_ms(&mut raw).await;
        assert_eq!(
            after / WINDOW_MS,
            first + 1,
            "the second batch left window 1"
        );
        assert!(
            after % WINDOW_MS < 2_000,
            "the second batch outlived second 2"
        );

        for outcome in second {
            // previous 10 at second 1..2: admissible from second 6, so the integer wait is 5 s.
            let AdmitOutcome::Rejected {
                kind: LimitKind::Requests,
                retry_after: Some(retry),
                limit_is_zero: false,
                compensated: true,
                ..
            } = outcome
            else {
                panic!("D-W1 admitted or rejected otherwise: {outcome:?}");
            };
            assert_eq!(retry.secs, 5);
        }
        // The rejected batch counts nowhere: the stored window is still the first one.
        assert_eq!(window(&mut raw, &keys.rpm).await, (Some(first), 10, 0));
    })
    .await
    .expect("D-W1 exceeded 90 s");
}

/// D-W2: window indices and key names come from Redis `TIME` alone (`RedisLimiter::new` takes
/// no clock, keys carry no local date), so two instances writing one scope share one counter.
/// v1 keyed its minute buckets by the instance's local time zone and split the count.
#[tokio::test]
async fn d_w2() {
    let t = TestRedis::new("diff_d_w2").unwrap();
    let (a, b) = (limiter(&t, PERMIT_TTL).await, limiter(&t, PERMIT_TTL).await);
    let mut raw = t.connection().await.unwrap();
    let limits = rates(Some(100), Some(10_000), Some(100_000), None);
    let one = || request(vec![scope_req(key_scope("k1"), limits, 10, false)]);
    away_from_window_end(&mut raw).await;

    let before = redis_now_ms(&mut raw).await;
    let mut grants = Vec::new();
    for _ in 0..3 {
        grants.extend(granted(a.admit(&one()).await.unwrap()));
    }
    for _ in 0..4 {
        grants.extend(granted(b.admit(&one()).await.unwrap()));
    }
    let after = redis_now_ms(&mut raw).await;

    let windows = (before / WINDOW_MS)..=(after / WINDOW_MS);
    let days = utc_day(before)..=utc_day(after);
    for grant in &grants {
        assert!(windows.contains(&grant.rpm_window), "{grant:?}");
        assert_eq!(grant.window_index, grant.rpm_window);
        assert!(days.contains(&grant.day), "{grant:?}");
    }
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    assert_eq!(window(&mut raw, &keys.rpm).await.1, 3 + 4);
    assert_eq!(window(&mut raw, &keys.tpm).await.1, 10 * (3 + 4));
    assert_eq!(
        get_u64(&mut raw, &keys.tpd(grants[0].day)).await,
        Some(10 * (3 + 4))
    );
}

/// D-A1: two instances each send the full rpm at once. v1 over-admitted through its
/// read-modify-write race; here exactly the limit passes and the rejected requests count nowhere.
#[tokio::test]
async fn d_a1() {
    let t = TestRedis::new("diff_d_a1").unwrap();
    let (a, b) = (limiter(&t, PERMIT_TTL).await, limiter(&t, PERMIT_TTL).await);
    let mut raw = t.connection().await.unwrap();
    let requests: Vec<AdmitRequest> = (0..20)
        .map(|_| {
            request(vec![scope_req(
                key_scope("k1"),
                rates(Some(10), None, None, None),
                0,
                false,
            )])
        })
        .collect();
    away_from_window_end(&mut raw).await;

    let (from_a, from_b) = tokio::join!(
        join_all(requests[..10].iter().map(|r| a.admit(r))),
        join_all(requests[10..].iter().map(|r| b.admit(r))),
    );

    let outcomes: Vec<AdmitOutcome> = from_a
        .into_iter()
        .chain(from_b)
        .map(Result::unwrap)
        .collect();
    let admitted = outcomes
        .iter()
        .filter(|o| matches!(o, AdmitOutcome::Admitted(_)))
        .count();
    assert_eq!(admitted, 10, "over-admission must be 0: {outcomes:?}");
    assert!(
        outcomes
            .iter()
            .filter_map(rejected_kind)
            .all(|kind| kind == LimitKind::Requests)
    );
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    assert_eq!(window(&mut raw, &keys.rpm).await.1, 10);
}

/// D-T1: tpm 1000, input 900, max_tokens 500. v1 admitted (0 < 1000) and counted 1400 after the
/// call; the reservation of the full input plus the capped output (1400) is refused up front.
#[tokio::test]
async fn d_t1() {
    let t = TestRedis::new("diff_d_t1").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let limits = rates(Some(100), Some(1_000), None, None);
    let reserve = |uncached: u64, max_output: u64| {
        ratelimit::reserved_tokens(
            limits.tpm_basis,
            limits.count_cache_read,
            InputTokens {
                uncached,
                cache_read: 0,
            },
            max_output,
            1,
        )
        .unwrap()
    };
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    away_from_window_end(&mut raw).await;

    assert_eq!(reserve(900, 500), 1_400);
    let outcome = limiter
        .admit(&request(vec![scope_req(
            key_scope("k1"),
            limits,
            reserve(900, 500),
            false,
        )]))
        .await
        .unwrap();
    assert_eq!(
        outcome,
        AdmitOutcome::Rejected {
            scope: key_scope("k1"),
            kind: LimitKind::Tokens,
            retry_after: None,
            limit_is_zero: false,
            compensated: true,
        }
    );
    assert!(
        !exists(&mut raw, &keys.tpm).await,
        "a refused reservation was counted"
    );

    // A request that fits is counted at admission, not after the call.
    let grants = granted(
        limiter
            .admit(&request(vec![scope_req(
                key_scope("k1"),
                limits,
                reserve(400, 500),
                false,
            )]))
            .await
            .unwrap(),
    );
    assert_eq!(grants[0].reserved_tokens, 900);
    assert_eq!(window(&mut raw, &keys.tpm).await.1, 900);
}

/// D-T2: `tpm_basis = input`, input 1000 of which 800 are cache reads. v1 counted the total; the
/// scope's `count_cache_read` decides: `false` (the v3 default) counts 200, `true` counts 1000.
#[tokio::test]
async fn d_t2() {
    let t = TestRedis::new("diff_d_t2").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let input = InputTokens {
        uncached: 200,
        cache_read: 800,
    };
    away_from_window_end(&mut raw).await;

    for (id, count_cache_read, expected) in [("k_off", false, 200), ("k_on", true, 1_000)] {
        let limits = RateLimits {
            tpm_basis: TpmBasis::Input,
            count_cache_read,
            ..rates(None, Some(100_000), None, None)
        };
        let cost =
            ratelimit::reserved_tokens(limits.tpm_basis, limits.count_cache_read, input, 500, 1)
                .unwrap();
        assert_eq!(cost, expected, "count_cache_read = {count_cache_read}");
        let grants = granted(
            limiter
                .admit(&request(vec![scope_req(
                    key_scope(id),
                    limits,
                    cost,
                    false,
                )]))
                .await
                .unwrap(),
        );
        assert_eq!(grants[0].reserved_tokens, expected);
        let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope(id));
        assert_eq!(window(&mut raw, &keys.tpm).await.1, expected);
    }
}

/// Model groups, deployments and team settings written to a fresh database and read back
/// through the configuration snapshot, the way admission receives them (D14).
struct GroupSettings {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
    tenant: FixtureIds,
}

impl GroupSettings {
    async fn open(case: &str) -> GroupSettings {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let pools = PgPools::connect(&PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-limiter-diff".to_owned(),
            close_timeout: Duration::from_secs(30),
        })
        .await
        .unwrap();
        let tenant = TenantFixture::insert_org_team_key(&pool).await.unwrap();
        GroupSettings {
            db,
            pool,
            pools,
            tenant,
        }
    }

    /// A gateway-wide model group with the `admission` JSON (D14).
    async fn group(&self, admission: &str) -> ModelGroupId {
        let id = ModelGroupId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO model_groups (id, name, admission) VALUES ($1, $2, $3::text::jsonb)",
            to_uuid(id.ulid()),
            format!("diff-group-{id}"),
            admission
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn deployment(&self, group: ModelGroupId, tpm: Option<i64>, ptu_count: Option<i32>) {
        sqlx::query!(
            "INSERT INTO deployments (id, model_group_id, provider, endpoint, upstream_model, tpm, ptu_count)
             VALUES ($1, $2, 'openai', '{\"kind\":\"url\",\"base_url\":\"https://api.openai.com\"}'::jsonb, 'gpt-4o', $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(group.ulid()),
            tpm,
            ptu_count
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn team(&self, priority_class: Option<&str>, ptu_share: Option<Decimal>) {
        sqlx::query!(
            "UPDATE teams SET priority_class = $2, ptu_share = $3 WHERE id = $1",
            to_uuid(self.tenant.team),
            priority_class,
            ptu_share
        )
        .execute(&self.pool)
        .await
        .unwrap();
    }

    async fn snapshot(&self) -> ConfigSnapshotData {
        PgSnapshotSource::new(
            &self.pools,
            SecretValue::new(self.db.url()),
            format!("litellm-test-diff-{}", Ulid::new()),
        )
        .load_full()
        .await
        .unwrap()
    }

    async fn close(self) {
        self.pools.close().await.unwrap();
        self.pool.close().await;
        drop(self.db);
    }
}

fn admission_of(snapshot: &ConfigSnapshotData, group: ModelGroupId) -> GroupAdmission {
    snapshot
        .global
        .model_groups
        .iter()
        .find(|g| g.id == group)
        .and_then(|g| g.settings.as_ref())
        .map(|s| s.admission.clone())
        .unwrap()
}

/// The capacity facts of `group`'s deployments, as admission reads them from the snapshot.
fn capacities(snapshot: &ConfigSnapshotData, group: ModelGroupId) -> Vec<DeploymentCapacity> {
    snapshot
        .global
        .deployments
        .iter()
        .filter(|d| d.model_group_id == group)
        .map(DeploymentRow::capacity)
        .collect()
}

fn team_row(snapshot: &ConfigSnapshotData, tenant: FixtureIds) -> &TeamRow {
    snapshot.orgs[&OrgId::new(tenant.org)]
        .teams
        .iter()
        .find(|team| team.id == TeamId::new(tenant.team))
        .unwrap()
}

/// D-T3: no `max_tokens`. v3 derived `min(1024, 0.25 x smallest tpm)` and could rewrite the
/// request; the output reserved is the group's configured `default_max_output_tokens` (300).
/// Without it, the bound is the model's context capacity (the catalog's `max_output_tokens`);
/// without that either, the output is unboundable and a hard-budget scope rejects (Task 4).
/// The chain is domain `output_cap`; Task 21 puts its result into `CallPlan.max_output`.
#[tokio::test]
async fn d_t3() {
    bounded(async {
        let s = GroupSettings::open("diff_d_t3").await;
        let configured = s.group("{\"default_max_output_tokens\":300}").await;
        let unset = s.group("{}").await;
        let snapshot = s.snapshot().await;
        let t = TestRedis::new("diff_d_t3").unwrap();
        let limiter = limiter(&t, PERMIT_TTL).await;
        let mut raw = t.connection().await.unwrap();
        let input = InputTokens {
            uncached: 1_000,
            cache_read: 0,
        };
        let context = gpt4o().capabilities.max_output_tokens;
        let context_capacity = context.unwrap();
        away_from_window_end(&mut raw).await;

        let group_default = |group| admission_of(&snapshot, group).default_max_output_tokens;
        let max_output = output_cap(None, group_default(configured), context).unwrap();
        assert_eq!(max_output, 300);
        let limits = rates(None, Some(100_000), None, None);
        let reserved =
            ratelimit::reserved_tokens(limits.tpm_basis, false, input, max_output, 1).unwrap();
        let grants = granted(
            limiter
                .admit(&request(vec![scope_req(
                    group_scope(configured),
                    limits,
                    reserved,
                    false,
                )]))
                .await
                .unwrap(),
        );
        assert_eq!(grants[0].reserved_tokens, 1_000 + 300);
        let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &group_scope(configured));
        assert_eq!(window(&mut raw, &keys.tpm).await.1, 1_300);
        let bound = |output_cap: u64| {
            unit_upper_bound(
                BoundUnit::OutputText,
                &BoundInputs {
                    input_tokens: Some(1_000),
                    output_cap: Some(output_cap),
                    n: 1,
                    ..BoundInputs::default()
                },
            )
        };
        assert_eq!(bound(max_output), Ok(Quantity::from_u64(300)));

        // Unset: the context capacity of the served model bounds the output.
        assert_eq!(group_default(unset), None);
        let unset_cap = output_cap(None, group_default(unset), context).unwrap();
        assert_eq!(unset_cap, context_capacity);
        assert_ne!(unset_cap, 300);
        assert_eq!(bound(unset_cap), Ok(Quantity::from_u64(context_capacity)));
        // No capacity either: unboundable, so a hard-budget scope cannot admit the call.
        assert_eq!(
            output_cap(None, group_default(unset), None),
            Err(Unboundable {
                unit: "output_text",
                reason: "missing_input",
            })
        );
        s.close().await;
    })
    .await;
}

/// D-T4: a stream the client abandons. v1 counted nothing; the operation settles on
/// `PartialEvidence` (Task 10) and the limiter takes the difference back out of the window the
/// tokens were reserved in (`settle_delta`).
#[tokio::test]
async fn d_t4() {
    bounded(async {
        let l = Ledger::open("diff_d_t4", 2).await;
        let t = TestRedis::new("diff_d_t4").unwrap();
        let limiter = limiter(&t, PERMIT_TTL).await;
        let mut raw = t.connection().await.unwrap();
        let deployment = l.deployment().await;
        let entry = gpt4o();
        away_from_window_end(&mut raw).await;

        let limits = rates(None, Some(100_000), Some(1_000_000), None);
        let reserved = ratelimit::reserved_tokens(
            limits.tpm_basis,
            limits.count_cache_read,
            InputTokens {
                uncached: 1_200,
                cache_read: 0,
            },
            1_000,
            1,
        )
        .unwrap();
        let grants = granted(
            limiter
                .admit(&request(vec![scope_req(
                    l.scope(ScopeKind::Key),
                    limits,
                    reserved,
                    false,
                )]))
                .await
                .unwrap(),
        );
        let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0.50");
        batch.ops[0].deployment = Some(deployment);
        let op = l.repo.admit(batch).await.unwrap().ops[0].clone();
        let lease = l
            .repo
            .dispatch(&[op.id], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;

        let evidence = PartialEvidence {
            observed_input: Some(1_200),
            forwarded_output: 300,
            safety_factor: SafetyFactor::DEFAULT,
            reason: PartialReason::ClientCancelled,
        };
        let item = settle_item_partial(
            op.id,
            evidence,
            1_200,
            llm_detail(&l, deployment, Usage::default()),
            &Pricing {
                prices: &entry.lowered.prices,
                adjustments: &entry.lowered.adjustments,
                ctx: PricingContext {
                    at: op.event_at,
                    explicit_cache: false,
                    price_version: l.price,
                },
            },
        )
        .unwrap();
        let outcome = settle_item(&l, Some(lease), item).await.unwrap();
        assert!(
            matches!(
                outcome,
                SettleOutcome::Applied {
                    state: BillingOpState::Settled,
                    ..
                }
            ),
            "{outcome:?}"
        );
        assert_eq!(l.state(op.id).await, "settled");

        // The tokens the ledger billed (`partial_usage`) are the ones the limiter settles.
        let billed = partial_usage(&evidence, 1_200).unwrap();
        let actual = billed.input_uncached + billed.output_text;
        assert_eq!(actual, 1_200 + 360);
        let now_window = redis_now_ms(&mut raw).await / WINDOW_MS;
        assert_eq!(
            ratelimit::settle_delta(grants[0].window_index, now_window, reserved, actual),
            Ok(SettleTarget::ReservationWindow {
                delta: 1_560 - 2_200
            })
        );
        limiter.settle(&grants, actual).await.unwrap();
        let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &l.scope(ScopeKind::Key));
        let (w, cur, _) = window(&mut raw, &keys.tpm).await;
        assert_eq!((w, cur), (Some(grants[0].window_index), 1_560));
        assert_eq!(
            get_u64(&mut raw, &keys.tpd(grants[0].day)).await,
            Some(1_560)
        );
        l.close().await;
    })
    .await;
}

/// D-C1: max_parallel 2 while two streams outlive the permit TTL (3 s) by renewing every second
/// (TTL / 3) for 7 s. v1 reset its per-minute bucket and let two more in; the third request is
/// rejected for the whole time and holds no permit.
#[tokio::test]
async fn d_c1() {
    let t = TestRedis::new("diff_d_c1").unwrap();
    let ttl = Duration::from_secs(3);
    let renew_every = Duration::from_secs(1);
    let limiter = limiter(&t, ttl).await;
    let mut raw = t.connection().await.unwrap();
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    let scopes = [key_scope("k1")];
    let one = || {
        request(vec![scope_req(
            key_scope("k1"),
            rates(None, None, None, Some(2)),
            0,
            true,
        )])
    };
    let (s1, s2, third) = (one(), one(), one());
    assert!(granted(limiter.admit(&s1).await.unwrap())[0].permit);
    assert!(granted(limiter.admit(&s2).await.unwrap())[0].permit);

    let start = tokio::time::Instant::now();
    let mut last_renewal = start;
    let mut attempts = 0;
    while start.elapsed() < Duration::from_secs(7) {
        if last_renewal.elapsed() >= renew_every {
            for stream in [&s1, &s2] {
                let renewed = limiter
                    .renew(&scopes, &stream.request_token, ttl)
                    .await
                    .unwrap();
                assert_eq!(renewed, 1, "a renewed stream lost its permit");
            }
            last_renewal = tokio::time::Instant::now();
        }
        let outcome = limiter.admit(&third).await.unwrap();
        assert_eq!(
            rejected_kind(&outcome),
            Some(LimitKind::Concurrency),
            "after {:?}",
            start.elapsed()
        );
        attempts += 1;
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    assert!(attempts >= 20, "only {attempts} attempts in 7 s");
    let held: Vec<String> = permits(&mut raw, &keys.conc)
        .await
        .into_iter()
        .map(|(member, _)| member)
        .collect();
    assert_eq!(held.len(), 2);
    assert!(!held.contains(&third.request_token));

    limiter.release(&scopes, &s1.request_token).await.unwrap();
    assert!(granted(limiter.admit(&third).await.unwrap())[0].permit);
}

/// Every counter and permit of `scopes`.
async fn states(
    conn: &mut MultiplexedConnection,
    ks: &KeySpace,
    scopes: &[LimitScope],
    day: jiff::civil::Date,
) -> Vec<ScopeState> {
    let mut states = Vec::new();
    for scope in scopes {
        states.push(scope_state(conn, &ScopeKeys::new(ks, scope), day, "none").await);
    }
    states
}

/// D-C2: a request rejected by rpm in one scope counts in no scope and holds no permit. v3
/// incremented the windows of the batch before checking and never rolled them back.
#[tokio::test]
async fn d_c2() {
    let t = TestRedis::new("diff_d_c2").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let ks = KeySpace::new(t.prefix());
    let team = LimitScope::owner(ScopeKind::Team, "t1");
    let org = LimitScope::owner(ScopeKind::Org, "o1");
    let full = rates(Some(100), Some(10_000), Some(100_000), Some(5));
    let scopes = vec![
        scope_req(key_scope("k1"), full, 50, true),
        scope_req(team.clone(), rates(Some(1), None, None, None), 50, false),
        scope_req(org.clone(), full, 50, true),
    ];
    away_from_window_end(&mut raw).await;
    let baseline = granted(limiter.admit(&request(scopes.clone())).await.unwrap());
    let all = [key_scope("k1"), team.clone(), org.clone()];
    let before = states(&mut raw, &ks, &all, baseline[0].day).await;

    let rejected = request(scopes);
    let outcome = limiter.admit(&rejected).await.unwrap();

    let AdmitOutcome::Rejected {
        scope,
        kind: LimitKind::Requests,
        limit_is_zero: false,
        compensated: true,
        ..
    } = outcome
    else {
        panic!("not a compensated rpm rejection: {outcome:?}");
    };
    assert_eq!(scope, team);
    assert_eq!(
        states(&mut raw, &ks, &all, baseline[0].day).await,
        before,
        "the rejected request still counts"
    );
    for scope in [key_scope("k1"), org] {
        let held = permits(&mut raw, &ScopeKeys::new(&ks, &scope).conc).await;
        assert!(
            held.iter()
                .all(|(member, _)| *member != rejected.request_token)
        );
    }
}

/// D-C3: a holder that stops renewing (a crashed process) loses its permit once the TTL (3 x the
/// renewal interval) passes. v3 kept it for 3600 s.
#[tokio::test]
async fn d_c3() {
    let t = TestRedis::new("diff_d_c3").unwrap();
    let ttl = Duration::from_secs(3);
    let limiter = limiter(&t, ttl).await;
    let mut raw = t.connection().await.unwrap();
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    let one = || {
        request(vec![scope_req(
            key_scope("k1"),
            rates(None, None, None, Some(1)),
            0,
            true,
        )])
    };
    let (crashed, next) = (one(), one());
    let taken = tokio::time::Instant::now();
    assert!(granted(limiter.admit(&crashed).await.unwrap())[0].permit);

    tokio::time::sleep(Duration::from_secs(2)).await;
    assert!(taken.elapsed() < ttl);
    assert_eq!(
        rejected_kind(&limiter.admit(&next).await.unwrap()),
        Some(LimitKind::Concurrency),
        "the permit vanished before its TTL"
    );

    tokio::time::sleep((ttl + Duration::from_millis(300)).saturating_sub(taken.elapsed())).await;
    assert!(
        !exists(&mut raw, &keys.conc).await,
        "the abandoned permit outlived its TTL"
    );
    assert!(granted(limiter.admit(&next).await.unwrap())[0].permit);
}

/// D-Z1: a limit of 0 rejects everything and says so (`limit_is_zero`), apart from an
/// exhausted limit; v1 answered "Max parallel request limit reached". The same holds for the
/// degraded in-process limiter.
#[tokio::test]
async fn d_z1() {
    let t = TestRedis::new("diff_d_z1").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let (_live, instances) = watch::channel(1_u32);
    let local = LocalLimiter::new(instances);
    for (id, limits, kind) in [
        ("rpm", rates(Some(0), None, None, None), LimitKind::Requests),
        ("tpm", rates(None, Some(0), None, None), LimitKind::Tokens),
        (
            "tpd",
            rates(None, None, Some(0), None),
            LimitKind::DailyTokens,
        ),
        (
            "conc",
            rates(None, None, None, Some(0)),
            LimitKind::Concurrency,
        ),
    ] {
        let expected = AdmitOutcome::Rejected {
            scope: key_scope(id),
            kind,
            retry_after: None,
            limit_is_zero: true,
            compensated: true,
        };
        let one = request(vec![scope_req(key_scope(id), limits, 1, true)]);
        assert_eq!(limiter.admit(&one).await.unwrap(), expected);
        let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope(id));
        assert!(
            !exists(&mut raw, &keys.rpm).await,
            "{id}: a zero limit counted"
        );
        if kind != LimitKind::Concurrency {
            let degraded = request(vec![scope_req(key_scope(id), limits, 1, false)]);
            assert_eq!(local.admit(&degraded), expected, "degraded {id}");
        }
    }
}

/// D-R1: Redis down. v1/v3 let traffic through (DualCache, or per-instance memory windows worth
/// the limit times the instance count). The default is fail-closed (`Unavailable`, answered
/// 503 by Task 21); an explicit `fail_open` scope is held to `ceil(limit / live instances)` per
/// instance (the `ratelimit_degraded` alert is Task 21's).
#[tokio::test]
async fn d_r1() {
    let t = TestRedis::new("diff_d_r1").unwrap();
    let client = connect(&t).await;
    let limiter = RedisLimiter::new(client.clone(), KeySpace::new(t.prefix()), PERMIT_TTL);
    let id = client.connection_id().await.unwrap();
    kill_client(&t, id).await.unwrap();
    let limits = rates(Some(10), None, None, None);
    let one = || request(vec![scope_req(key_scope("k1"), limits, 0, false)]);

    assert_eq!(limiter.admit(&one()).await, Err(LimiterError::Unavailable));

    let (live, instances) = watch::channel(4_u32);
    let local = LocalLimiter::new(instances);
    let admitted = |n: usize| {
        for _ in 0..n {
            granted(local.admit(&one()));
        }
        assert_eq!(
            rejected_kind(&local.admit(&one())),
            Some(LimitKind::Requests)
        );
    };
    // ceil(10 / 4) = 3 per instance.
    admitted(10_usize.div_ceil(4));
    // One instance fewer: ceil(10 / 3) = 4, one more than already counted.
    live.send(3).unwrap();
    admitted(10_usize.div_ceil(3) - 10_usize.div_ceil(4));
}

/// D-H1: a successful response carries both header families: the generic headers of the
/// tightest scope (v1 sent the key's only) and one set per v3 scope name (`api_key`, `team`,
/// `organization`, `tag`), where several tags keep only the tightest. Remaining counts are the
/// Redis windows after admission.
#[tokio::test]
async fn d_h1() {
    let t = TestRedis::new("diff_d_h1").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let scopes = vec![
        scope_req(
            key_scope("k1"),
            rates(Some(10), None, None, None),
            100,
            false,
        ),
        scope_req(
            LimitScope::owner(ScopeKind::Team, "t1"),
            rates(Some(6), None, None, None),
            100,
            false,
        ),
        scope_req(
            LimitScope::owner(ScopeKind::Org, "o1"),
            rates(Some(100), None, None, None),
            100,
            false,
        ),
        scope_req(
            LimitScope::owner(ScopeKind::Tag, "a"),
            rates(None, Some(1_000), None, None),
            100,
            false,
        ),
        scope_req(
            LimitScope::owner(ScopeKind::Tag, "b"),
            rates(None, Some(800), None, None),
            100,
            false,
        ),
    ];
    away_from_window_end(&mut raw).await;
    for _ in 0..4 {
        granted(limiter.admit(&request(scopes.clone())).await.unwrap());
    }
    let grants = granted(limiter.admit(&request(scopes)).await.unwrap());
    let usages: Vec<_> = grants.iter().map(|grant| grant.usage.clone()).collect();

    let headers = render(&usages, true);

    let pairs = |items: &[(&str, String)]| -> Vec<(String, String)> {
        items
            .iter()
            .map(|(name, value)| ((*name).to_owned(), value.clone()))
            .collect()
    };
    let reset = |scope: usize| format!("{}ms", usages[scope].reset_ms.unwrap());
    assert!(usages[1].reset_ms.unwrap() <= WINDOW_MS);
    assert_eq!(
        headers.generic,
        pairs(&[
            ("x-ratelimit-limit-requests", "6".to_owned()),
            ("x-ratelimit-remaining-requests", "1".to_owned()),
            ("x-ratelimit-reset-requests", reset(1)),
            ("x-ratelimit-limit-tokens", "800".to_owned()),
            ("x-ratelimit-remaining-tokens", "300".to_owned()),
            ("x-ratelimit-reset-tokens", reset(4)),
        ])
    );
    assert_eq!(
        headers.per_scope,
        pairs(&[
            ("x-ratelimit-api_key-limit-requests", "10".to_owned()),
            ("x-ratelimit-api_key-remaining-requests", "5".to_owned()),
            ("x-ratelimit-team-limit-requests", "6".to_owned()),
            ("x-ratelimit-team-remaining-requests", "1".to_owned()),
            ("x-ratelimit-organization-limit-requests", "100".to_owned()),
            (
                "x-ratelimit-organization-remaining-requests",
                "95".to_owned()
            ),
            ("x-ratelimit-tag-limit-tokens", "800".to_owned()),
            ("x-ratelimit-tag-remaining-tokens", "300".to_owned()),
        ])
    );
    assert_eq!(
        render(&usages, false),
        RateLimitHeaders {
            generic: headers.generic,
            per_scope: Vec::new(),
        }
    );
}

/// D-H2: a 429's `retry-after` is the earliest second the request is admissible again (v1: the
/// float seconds to the minute boundary; v3: always the window length), and `reset_at` = the
/// rejection time plus it is a real recovery time. The counter is written by the test so the
/// wait is about 2.5 s instead of most of a minute.
#[tokio::test]
async fn d_h2() {
    let t = TestRedis::new("diff_d_h2").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &key_scope("k1"));
    let limit = 1_000;
    let call = |precheck_only: bool| AdmitRequest {
        precheck_only,
        ..request(vec![scope_req(
            key_scope("k1"),
            rates(Some(limit), None, None, None),
            0,
            false,
        )])
    };
    away_from_window_end(&mut raw).await;

    // previous = limit and room = limit - current - 1: admissible after
    // (60 000 - elapsed) - room x 60 000 / previous ms, about 2 500 ms from now.
    let seeded = redis_now_ms(&mut raw).await;
    let elapsed = seeded % WINDOW_MS;
    let room = (57_500 - elapsed) / 60;
    redis::cmd("HSET")
        .arg(&keys.rpm)
        .arg("w")
        .arg(seeded / WINDOW_MS)
        .arg("cur")
        .arg(limit - 1 - room)
        .arg("prev")
        .arg(limit)
        .query_async::<i64>(&mut raw)
        .await
        .unwrap();
    let recovery = seeded + (WINDOW_MS - elapsed) - room * WINDOW_MS / limit;
    assert!((seeded + 2_500..seeded + 2_560).contains(&recovery));

    let outcome = limiter.admit(&call(false)).await.unwrap();
    let rejected_at = redis_now_ms(&mut raw).await;
    let AdmitOutcome::Rejected {
        kind: LimitKind::Requests,
        retry_after: Some(retry),
        ..
    } = outcome
    else {
        panic!("not rejected by rpm: {outcome:?}");
    };
    assert_eq!(retry.secs, 3, "whole seconds, rounded up from ~2.5 s");
    let reset_at = rejected_at + retry.secs * 1_000;
    assert!(reset_at >= recovery);

    // Before the recovery time it is still refused ...
    while redis_now_ms(&mut raw).await < seeded + 1_800 {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let early = limiter.admit(&call(true)).await.unwrap();
    assert!(redis_now_ms(&mut raw).await < recovery);
    assert_eq!(rejected_kind(&early), Some(LimitKind::Requests));
    // ... and at `reset_at` it is admitted.
    while redis_now_ms(&mut raw).await < reset_at {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    granted(limiter.admit(&call(false)).await.unwrap());
}

/// The group-scope request of a priority class (D-P1..D-P3), on group tpm capacity `capacity`.
fn classed(
    group: ModelGroupId,
    tokens: u64,
    class: &str,
    shares: &BTreeMap<String, Decimal>,
    admission: &GroupAdmission,
    capacity: u64,
) -> ScopeRequest {
    ScopeRequest {
        priority: Some(PriorityCheck {
            class: class.to_owned(),
            share: shares[class],
            saturation_threshold: admission.saturation_threshold,
            capacity_rpm: None,
            capacity_tpm: Some(capacity),
        }),
        ..scope_req(
            group_scope(group),
            rates(None, None, None, None),
            tokens,
            false,
        )
    }
}

/// D-P1: group tpm 1000, three keys without a priority, 400 used (40 % < 50 %). v1 split the
/// remainder per active key (200 each); the default pool (0.25 = 250) is not enforced below the
/// saturation threshold, so one key may use up to the whole 1000. Above it the pool applies.
#[tokio::test]
async fn d_p1() {
    bounded(async {
        let s = GroupSettings::open("diff_d_p1").await;
        let group = s.group("{}").await;
        for tpm in [400, 300, 300] {
            s.deployment(group, Some(tpm), None).await;
        }
        let snapshot = s.snapshot().await;
        let admission = admission_of(&snapshot, group);
        let capacity = group_capacity(&capacities(&snapshot, group), CapacityDim::Tpm).unwrap();
        assert_eq!(capacity, 1_000);
        let shares = normalize_shares(&admission.priority_reservation, admission.default_priority);
        let class = effective_class(None, None, None, &BTreeSet::new(), &shares)
            .unwrap_or_else(|| DEFAULT_CLASS.to_owned());
        assert_eq!(class_limit(capacity, shares[&class]), 250);
        let t = TestRedis::new("diff_d_p1").unwrap();
        let limiter = limiter(&t, PERMIT_TTL).await;
        let mut raw = t.connection().await.unwrap();
        let from_key = |key: &str, tokens: u64| {
            request(vec![
                scope_req(key_scope(key), rates(None, None, None, None), tokens, false),
                classed(group, tokens, &class, &shares, &admission, capacity),
            ])
        };
        away_from_window_end(&mut raw).await;

        granted(
            limiter
                .admit(&request(vec![scope_req(
                    group_scope(group),
                    rates(None, None, None, None),
                    400,
                    false,
                )]))
                .await
                .unwrap(),
        );
        granted(limiter.admit(&from_key("k1", 600)).await.unwrap());
        // Saturated now (100 %): the default pool of 250, already used by 600, applies.
        for key in ["k2", "k3"] {
            let outcome = limiter.admit(&from_key(key, 1)).await.unwrap();
            assert_eq!(
                rejected_kind(&outcome),
                Some(LimitKind::PriorityShare),
                "{key}"
            );
        }
        s.close().await;
    })
    .await;
}

/// D-P2: saturation 60 %, `high` 0.9 and default 0.25 sum above 1 and are normalized to
/// 0.78 / 0.22 (v1 did not normalize); each class is then held to its share of the capacity.
#[tokio::test]
async fn d_p2() {
    bounded(async {
        let s = GroupSettings::open("diff_d_p2").await;
        let group = s.group("{\"priority_reservation\":{\"high\":0.9}}").await;
        s.deployment(group, Some(1_000), None).await;
        let snapshot = s.snapshot().await;
        let admission = admission_of(&snapshot, group);
        let capacity = group_capacity(&capacities(&snapshot, group), CapacityDim::Tpm).unwrap();
        let shares = normalize_shares(&admission.priority_reservation, admission.default_priority);
        let rounded: BTreeMap<&str, Decimal> = shares
            .iter()
            .map(|(class, share)| (class.as_str(), share.round_dp(2)))
            .collect();
        assert_eq!(
            rounded,
            BTreeMap::from([
                (DEFAULT_CLASS, Decimal::new(22, 2)),
                ("high", Decimal::new(78, 2))
            ])
        );
        let (default_cap, high_cap) = (
            class_limit(capacity, shares[DEFAULT_CLASS]),
            class_limit(capacity, shares["high"]),
        );
        assert_eq!((default_cap, high_cap), (217, 782));
        let t = TestRedis::new("diff_d_p2").unwrap();
        let limiter = limiter(&t, PERMIT_TTL).await;
        let mut raw = t.connection().await.unwrap();
        let one = |class: &str, tokens: u64| {
            request(vec![classed(
                group, tokens, class, &shares, &admission, capacity,
            )])
        };
        away_from_window_end(&mut raw).await;
        granted(
            limiter
                .admit(&request(vec![scope_req(
                    group_scope(group),
                    rates(None, None, None, None),
                    600,
                    false,
                )]))
                .await
                .unwrap(),
        );

        for (class, cap) in [(DEFAULT_CLASS, default_cap), ("high", high_cap)] {
            let over = limiter.admit(&one(class, cap + 1)).await.unwrap();
            assert_eq!(
                rejected_kind(&over),
                Some(LimitKind::PriorityShare),
                "{class}"
            );
            granted(limiter.admit(&one(class, cap)).await.unwrap());
            let after = limiter.admit(&one(class, 1)).await.unwrap();
            assert_eq!(
                rejected_kind(&after),
                Some(LimitKind::PriorityShare),
                "{class}"
            );
        }
        s.close().await;
    })
    .await;
}

/// D-P3: the team's and the key's priority both set. v1 read the key's only; the team's wins,
/// and the `x-litellm-priority` header can only downgrade within the key's allowed classes.
/// The team class comes from the snapshot; key classes are not in the snapshot (they arrive
/// with the principal, Task 19) and are given directly. The request is counted under the
/// effective class.
#[tokio::test]
async fn d_p3() {
    bounded(async {
        let s = GroupSettings::open("diff_d_p3").await;
        let group = s
            .group("{\"priority_reservation\":{\"high\":0.6,\"low\":0.2},\"default_priority\":0.2}")
            .await;
        s.deployment(group, Some(1_000), None).await;
        s.team(Some("high"), None).await;
        let snapshot = s.snapshot().await;
        let admission = admission_of(&snapshot, group);
        let capacity = group_capacity(&capacities(&snapshot, group), CapacityDim::Tpm).unwrap();
        let shares = normalize_shares(&admission.priority_reservation, admission.default_priority);
        let team = team_row(&snapshot, s.tenant).priority_class.clone();
        assert_eq!(team.as_deref(), Some("high"));
        let allowed = BTreeSet::from(["high".to_owned(), "low".to_owned()]);
        let class = |team: Option<&str>, header: Option<&str>| {
            effective_class(team, Some("low"), header, &allowed, &shares)
        };

        assert_eq!(class(team.as_deref(), None).as_deref(), Some("high"));
        assert_eq!(class(team.as_deref(), Some("low")).as_deref(), Some("low"));
        // No upgrade: a team-less key of class `low` asking for `high` stays `low`.
        assert_eq!(class(None, Some("high")).as_deref(), Some("low"));

        let t = TestRedis::new("diff_d_p3").unwrap();
        let limiter = limiter(&t, PERMIT_TTL).await;
        let mut raw = t.connection().await.unwrap();
        let keys = ScopeKeys::new(&KeySpace::new(t.prefix()), &group_scope(group));
        away_from_window_end(&mut raw).await;
        for (header, tokens) in [(None, 30), (Some("low"), 7)] {
            let effective = class(team.as_deref(), header).unwrap();
            granted(
                limiter
                    .admit(&request(vec![classed(
                        group, tokens, &effective, &shares, &admission, capacity,
                    )]))
                    .await
                    .unwrap(),
            );
        }
        assert_eq!(window(&mut raw, &keys.class_tpm("high")).await.1, 30);
        assert_eq!(window(&mut raw, &keys.class_tpm("low")).await.1, 7);
        s.close().await;
    })
    .await;
}

/// The `(period_type, period_start, reserved)` of every account of `scope`.
async fn accounts_of(pool: &PgPool, scope: &LimitScope) -> Vec<(String, String, Decimal)> {
    sqlx::query!(
        r#"SELECT period_type, period_start::text AS "period_start!", reserved
             FROM budget_accounts
            WHERE scope_kind = $1 AND scope_id = $2
              AND resource_kind IS NOT DISTINCT FROM $3 AND resource_id IS NOT DISTINCT FROM $4"#,
        scope.kind.as_str(),
        scope.id,
        scope.resource.map(|r| r.kind().as_str()),
        scope.resource.map(|r| to_uuid(r.id()))
    )
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .map(|row| (row.period_type, row.period_start, row.reserved))
    .collect()
}

/// D-B1: a per-model budget whose legacy `budget_duration` was `30d` is a calendar month
/// (`BudgetPeriod::Month`): v1 opened a 30-day window at the first spend (day 5), the account
/// here starts on the first UTC day of the admission's month.
#[tokio::test]
async fn d_b1() {
    bounded(async {
        let l = Ledger::open("diff_d_b1", 2).await;
        let on_group = l
            .scope(ScopeKind::Key)
            .with_resource(ResourceRef::ModelGroup(l.group));
        let budget = BudgetScope {
            scope: on_group.clone(),
            budget: monthly("10.00"),
            policy_version: 1,
        };
        let admitted = admit(&l, vec![budget], "0.50").await.unwrap();

        let month = l.current_month().await;
        assert_eq!(
            accounts_of(&l.pool, &on_group).await,
            vec![("month".to_owned(), month.clone(), dec("0.50"))]
        );
        assert_eq!(
            period_start(BudgetPeriod::Month, admitted).to_string(),
            month
        );
        let fifth = "2026-11-05T09:00:00Z".parse().unwrap();
        assert_eq!(
            period_start(BudgetPeriod::Month, fifth),
            jiff::civil::date(2026, 11, 1)
        );
        l.close().await;
    })
    .await;
}

/// A hard budget of 1.00 with 0.99 already reserved: 0.01 left.
fn nearly_spent(scope: LimitScope, period: BudgetPeriod) -> BudgetScope {
    BudgetScope {
        scope,
        budget: Budget {
            hard_limit: Some(money("1.00")),
            soft_limit: None,
            period,
        },
        policy_version: 1,
    }
}

/// D-B2: a per-model budget with 0.01 left and a request bound of 0.05. v1 admitted
/// (spend < max) and overspent afterwards; the reservation fails (`BudgetExceeded`, 402) and
/// nothing beyond the limit is reserved.
#[tokio::test]
async fn d_b2() {
    bounded(async {
        let l = Ledger::open("diff_d_b2", 2).await;
        let on_group = l
            .scope(ScopeKind::Key)
            .with_resource(ResourceRef::ModelGroup(l.group));
        let budget = nearly_spent(on_group.clone(), BudgetPeriod::Month);
        admit(&l, vec![budget.clone()], "0.99").await.unwrap();

        let err = admit(&l, vec![budget], "0.05").await.unwrap_err();

        assert_eq!(
            err,
            AdmitError::BudgetExceeded {
                scope: on_group.clone(),
                available: money("0.01"),
            }
        );
        let accounts = accounts_of(&l.pool, &on_group).await;
        assert_eq!(accounts.len(), 1);
        assert_eq!(accounts[0].2, dec("0.99"), "the refused bound was reserved");
        l.close().await;
    })
    .await;
}

/// D-S1: an `agent_session` budget with 0.01 left and a request bound of 0.05. v1 admitted and
/// overspent; the reservation fails with `BudgetExceeded { scope: agent_session }`, the domain
/// form of `session_budget_exceeded` (402). Sessions come from P9; the scope is built directly.
#[tokio::test]
async fn d_s1() {
    bounded(async {
        let l = Ledger::open("diff_d_s1", 2).await;
        let session = LimitScope::owner(ScopeKind::AgentSession, "session-1");
        let budget = nearly_spent(session.clone(), BudgetPeriod::Total);
        admit(&l, vec![budget.clone()], "0.99").await.unwrap();

        let err = admit(&l, vec![budget], "0.05").await.unwrap_err();

        assert_eq!(
            err,
            AdmitError::BudgetExceeded {
                scope: session.clone(),
                available: money("0.01"),
            }
        );
        assert_eq!(
            accounts_of(&l.pool, &session).await,
            vec![("total".to_owned(), "1970-01-01".to_owned(), dec("0.99"))]
        );
        l.close().await;
    })
    .await;
}

/// D-I1: two organizations use the same session id with `max_iterations` 3. v1/v3 shared one
/// count across tenants; the count is per organization (`iter:{org:session}`), each rejecting
/// its own 4th iteration.
#[tokio::test]
async fn d_i1() {
    let t = TestRedis::new("diff_d_i1").unwrap();
    let limiter = limiter(&t, PERMIT_TTL).await;
    let mut raw = t.connection().await.unwrap();
    let ks = KeySpace::new(t.prefix());
    let (a, b) = (OrgId::new(Ulid::new()), OrgId::new(Ulid::new()));

    for org in [a, b] {
        for _ in 0..3 {
            assert_eq!(
                limiter.incr_iterations(org, "shared", 3).await.unwrap(),
                ratelimit::LimitCheck::Admit
            );
        }
    }
    for org in [a, b] {
        assert_eq!(
            limiter.incr_iterations(org, "shared", 3).await.unwrap(),
            ratelimit::LimitCheck::Rejected {
                retry_after_ms: None
            }
        );
        assert_eq!(
            get_u64(&mut raw, &iterations_key(&ks, org, "shared")).await,
            Some(3)
        );
    }
    assert_ne!(
        iterations_key(&ks, a, "shared"),
        iterations_key(&ks, b, "shared")
    );
}

/// D-PTU1: team `ptu_share` 0.25 and PTU deployments (`ptu_count` set) of 600 + 400 tpm in the
/// group (a pay-as-you-go deployment does not count): an estimate of 300 tokens exceeds the
/// share of 250 and is refused with `request_exceeds_ptu_share` (400); 250 passes.
#[tokio::test]
async fn d_ptu1() {
    bounded(async {
        let s = GroupSettings::open("diff_d_ptu1").await;
        let group = s.group("{}").await;
        s.deployment(group, Some(600), Some(1)).await;
        s.deployment(group, Some(400), Some(2)).await;
        s.deployment(group, Some(5_000), None).await;
        s.team(None, Some(Decimal::new(25, 2))).await;
        let snapshot = s.snapshot().await;
        let share = team_row(&snapshot, s.tenant).ptu_share.unwrap();
        let capacity = ptu_capacity(&capacities(&snapshot, group)).unwrap();
        assert_eq!(capacity, 1_000);

        let refused = ptu_share_check(300, capacity, share).unwrap_err();
        assert_eq!((refused.estimate, refused.allowed), (300, 250));
        assert!(
            refused.to_string().starts_with("request_exceeds_ptu_share"),
            "{refused}"
        );
        assert_eq!(ptu_share_check(250, capacity, share), Ok(()));
        s.close().await;
    })
    .await;
}

/// Admits a one-operation batch of the fixture tenant under `budgets`; the admission's
/// `event_at` on success.
async fn admit(
    l: &Ledger,
    budgets: Vec<BudgetScope>,
    bound: &str,
) -> Result<jiff::Timestamp, AdmitError> {
    let admitted = l.repo.admit(l.batch(budgets, bound)).await?;
    Ok(admitted.ops[0].event_at)
}
