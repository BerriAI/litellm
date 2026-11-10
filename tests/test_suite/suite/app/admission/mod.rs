//! Admission (plan Task 11, Task 21): the backlog guard over the real ledger (§8.7 backlog
//! isolation, §8.2 contract pause; D9, R8) — the uncertain counts come from real
//! `Settle { Unknown }` transitions and the pause from a real contract overage — and the explicit
//! failure mappings of the admission service (E-T10-1, E-T20-1). The orchestration itself is
//! covered end to end in [`e2e`]; the live Redis failover in [`live`].

pub(crate) mod e2e;
mod live;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::admission::backlog::{BacklogBlocked, BacklogConfig, BacklogGuard};
use litellm_app::admission::degrade::LocalLimiter;
use litellm_app::admission::{AdmissionFailure, AdmissionShape, RateLimitRejection};
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::admission::priority::PtuShareExceeded;
use litellm_domain::billing::{BillingEvent, SettlementBasis};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::meter::{Meter, OutputUnit, TokenKind};
use litellm_domain::error::DomainError;
use litellm_domain::ids::{DeploymentId, InstanceId, OperationId, OrgId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::limits::{Enforce, LimitScope, RateLimits, ScopeKind};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::usage::Usage;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::{
    AdmitError, BillingError, BillingRepo, EffectError, SettleItem, SettlementBatch,
};
use litellm_ports::end_users::EndUserError;
use litellm_ports::jobs::JobError;
use litellm_ports::limits::{AdmitOutcome, AdmitRequest, LimitKind, PriorityCheck, ScopeRequest};
use litellm_test_suite::pg::terminate_own_backends;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use rust_decimal::Decimal;
use sqlx::PgPool;
use sqlx::types::Uuid;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::infra_postgres::billing::{
    LEDGER_APP, Ledger, gpt4o_cost, llm_detail, monthly, settlement,
};
use crate::support::{bounded, capture_logs, logged_times, wait_for_lock_waiters};

/// `(org_id, dedup_key)` of every `uncertain_backlog` outbox row.
async fn backlog_alerts(pool: &PgPool) -> Vec<(Option<Uuid>, Option<String>)> {
    sqlx::query!(
        "SELECT org_id, dedup_key FROM event_outbox WHERE kind = 'uncertain_backlog'
          ORDER BY created_seq"
    )
    .fetch_all(pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| (r.org_id, r.dedup_key))
    .collect()
}

/// `n` operations of `tenant` on `deployment`, admitted, dispatched and settled `Unknown` in one
/// transaction each: uncertain, counted in the backlog by the settlement engine.
async fn uncertain(l: &Ledger, tenant: FixtureIds, deployment: DeploymentId, n: u32) {
    let mut batch = l.batch(Vec::new(), "0.01");
    batch.attribution = l.attribution(tenant);
    let template = batch.ops[0].clone();
    batch.ops = (0..n)
        .map(|part| {
            let mut op = template.clone();
            op.key.part_index = part;
            op.deployment = Some(deployment);
            op
        })
        .collect();
    let ids: Vec<_> = l
        .repo
        .admit(batch)
        .await
        .unwrap()
        .ops
        .iter()
        .map(|op| op.id)
        .collect();
    let lease = l
        .repo
        .dispatch(&ids, InstanceId::new(Ulid::new()))
        .await
        .unwrap()
        .lease;
    let items: Vec<SettleItem> = ids
        .iter()
        .map(|op| {
            let mut item = settlement(l, *op, Money::ZERO, SettlementBasis::Unknown);
            item.usage_detail = llm_detail(l, deployment, Usage::default());
            item
        })
        .collect();
    l.repo
        .settle(SettlementBatch {
            effects: Vec::new(),
            release: Vec::new(),
            lease: Some(lease),
            items,
        })
        .await
        .unwrap();
}

fn config(org: u64, platform: u64) -> BacklogConfig {
    BacklogConfig {
        org_deployment_threshold: org,
        platform_deployment_threshold: platform,
        refresh: Duration::from_millis(100),
    }
}

/// Polls `check` until it returns `want`, for at most 10 s (the D9 bound).
async fn eventually(
    guard: &BacklogGuard,
    org: OrgId,
    deployment: Option<DeploymentId>,
    hard_budget: bool,
    want: Result<(), BacklogBlocked>,
) {
    let start = Instant::now();
    while guard.check(org, deployment, hard_budget) != want {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "check({org}, {deployment:?}, {hard_budget}) is {:?}, want {want:?}",
            guard.check(org, deployment, hard_budget)
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn backlog_blocks_only_the_offending_org_on_that_deployment() {
    bounded(async {
        let l = Ledger::open("app_admission_backlog_org", 2).await;
        let (d, d2) = (l.deployment().await, l.deployment().await);
        let b = TenantFixture::insert_org_team_key(&l.pool).await.unwrap();
        uncertain(&l, l.tenant, d, 101).await;
        uncertain(&l, b, d, 5).await;
        uncertain(&l, l.tenant, d2, 5).await;
        let stop = CancellationToken::new();
        let (guard, refresh) = BacklogGuard::new(l.repo.clone(), config(100, 1000), stop.clone());
        tokio::spawn(refresh);
        let (a, b) = (OrgId::new(l.tenant.org), OrgId::new(b.org));
        eventually(&guard, a, Some(d), false, Err(BacklogBlocked::Org)).await;
        assert_eq!(guard.check(b, Some(d), false), Ok(()));
        assert_eq!(guard.check(a, Some(d2), false), Ok(()));
        // The guard alerts once per (org, deployment) and UTC hour, whatever the refreshes.
        tokio::time::sleep(Duration::from_millis(350)).await;
        let alerts = backlog_alerts(&l.pool).await;
        assert_eq!(alerts.len(), 1, "{alerts:?}");
        assert_eq!(alerts[0].0, Some(to_uuid(a.ulid())));
        let dedup = alerts[0].1.clone().unwrap();
        assert!(
            dedup.starts_with(&format!("uncertain_backlog:org:{a}:{d}:")),
            "{dedup}"
        );
        stop.cancel();
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn platform_threshold_blocks_deployment_for_all() {
    bounded(async {
        let l = Ledger::open("app_admission_backlog_platform", 2).await;
        let (d, d2) = (l.deployment().await, l.deployment().await);
        let b = TenantFixture::insert_org_team_key(&l.pool).await.unwrap();
        uncertain(&l, l.tenant, d, 80).await;
        uncertain(&l, b, d, 80).await;
        let stop = CancellationToken::new();
        let (guard, refresh) = BacklogGuard::new(l.repo.clone(), config(100, 150), stop.clone());
        tokio::spawn(refresh);
        let c = OrgId::new(Ulid::new());
        eventually(&guard, c, Some(d), false, Err(BacklogBlocked::Platform)).await;
        assert_eq!(
            guard.check(OrgId::new(l.tenant.org), Some(d), false),
            Err(BacklogBlocked::Platform)
        );
        assert_eq!(guard.check(c, Some(d2), false), Ok(()));
        tokio::time::sleep(Duration::from_millis(350)).await;
        let alerts = backlog_alerts(&l.pool).await;
        assert_eq!(alerts.len(), 1, "{alerts:?}");
        assert_eq!(alerts[0].0, None);
        let dedup = alerts[0].1.clone().unwrap();
        assert!(
            dedup.starts_with(&format!("uncertain_backlog:platform:{d}:")),
            "{dedup}"
        );
        stop.cancel();
        l.close().await;
    })
    .await;
}

#[tokio::test]
async fn contract_pause_blocks_only_hard_budget_admissions() {
    bounded(async {
        let l = Ledger::open("app_admission_contract_pause", 2).await;
        let d = l.deployment().await;
        // A real overage: upstream usage beyond the operation's output bound pauses `d` (R8).
        let bound_usage = Usage {
            input_uncached: 1000,
            output_text: 256,
            ..Usage::default()
        };
        let output = Meter::Output(OutputUnit::Token(TokenKind::Text));
        let mut batch = l.batch(vec![l.budget(ScopeKind::Team, monthly("10.00"))], "0");
        batch.ops[0].deployment = Some(d);
        batch.ops[0].bound = UpperBound {
            amount: gpt4o_cost(&l, &bound_usage, Timestamp::now()).total,
            units: BTreeMap::from([
                (Meter::TEXT_INPUT, Quantity::from_u64(1000)),
                (output, Quantity::from_u64(256)),
            ]),
            price_version: l.price,
        };
        let op = l.repo.admit(batch).await.unwrap().ops[0].id;
        let lease = l
            .repo
            .dispatch(&[op], InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        let usage = Usage {
            input_uncached: 1000,
            output_text: 400,
            ..Usage::default()
        };
        let mut item = settlement(&l, op, Money::ZERO, SettlementBasis::Authoritative);
        item.event = BillingEvent::Settle {
            basis: SettlementBasis::Authoritative,
        };
        item.cost = gpt4o_cost(&l, &usage, Timestamp::now());
        item.usage_detail = llm_detail(&l, d, usage);
        l.repo
            .settle(SettlementBatch {
                effects: Vec::new(),
                release: Vec::new(),
                lease: Some(lease),
                items: vec![item],
            })
            .await
            .unwrap();
        assert!(l.repo.contract_pauses().await.unwrap().contains(&d));
        let stop = CancellationToken::new();
        let (guard, refresh) = BacklogGuard::new(l.repo.clone(), config(100, 1000), stop.clone());
        tokio::spawn(refresh);
        let a = OrgId::new(l.tenant.org);
        eventually(
            &guard,
            a,
            Some(d),
            true,
            Err(BacklogBlocked::ContractPaused),
        )
        .await;
        assert_eq!(guard.check(a, Some(d), false), Ok(()));
        l.repo
            .clear_contract_pause(d, UserId::new(l.tenant.user))
            .await
            .unwrap();
        eventually(&guard, a, Some(d), true, Ok(())).await;
        stop.cancel();
        l.close().await;
    })
    .await;
}

/// Every `BillingError` a ledger write can return maps to one named admission failure (E-T10-1):
/// a lost or taken-over lease, or a reserved operation recovery cancelled, never dispatches
/// (E-T11-1); unreachable storage is 503-class; anything else is a caller defect.
#[test]
fn billing_errors_map_explicitly() {
    let op = OperationId::new(Ulid::new());
    let cases = [
        (BillingError::NotFound(op), "invalid_plan", false),
        (
            BillingError::InvalidTransition {
                from: "cancelled",
                event: "dispatch",
            },
            "lease_lost",
            true,
        ),
        (
            BillingError::InvalidTransition {
                from: "dispatched",
                event: "dispatch",
            },
            "invalid_plan",
            false,
        ),
        (
            BillingError::StaleGeneration {
                presented: 1,
                current: 2,
            },
            "lease_lost",
            true,
        ),
        (BillingError::LeaseLost, "lease_lost", true),
        (BillingError::InvalidBatch("x"), "invalid_plan", false),
        (BillingError::Forbidden, "forbidden", false),
        (BillingError::Conflict, "persistence_unavailable", true),
        (
            BillingError::AccountNotFound("a".to_owned()),
            "invalid_plan",
            false,
        ),
        (
            BillingError::Fenced(JobError::LockLost),
            "invalid_plan",
            false,
        ),
        (
            BillingError::Persistence("down".to_owned()),
            "persistence_unavailable",
            true,
        ),
    ];
    for (error, code, unavailable) in cases {
        let failure = AdmissionFailure::from(error.clone());
        assert_eq!(failure.code(), code, "{error:?}");
        assert_eq!(failure.unavailable(), unavailable, "{error:?}");
    }
}

/// `AdmitError` maps explicitly, including its `Billing` variant (E-T10-1) and the team deleted
/// while the admission waited on its row (Task 15/19 carry).
#[test]
fn admit_errors_map_explicitly() {
    let team = LimitScope::owner(ScopeKind::Team, Ulid::new().to_string());
    let budget = LimitScope::owner(ScopeKind::Key, Ulid::new().to_string());
    let cases = [
        (
            AdmitError::BudgetExceeded {
                scope: budget.clone(),
                available: Money::ZERO,
            },
            AdmissionFailure::BudgetExceeded {
                scope: budget.clone(),
            },
        ),
        (
            AdmitError::Conflict,
            AdmissionFailure::PersistenceUnavailable,
        ),
        (
            AdmitError::Persistence("down".to_owned()),
            AdmissionFailure::PersistenceUnavailable,
        ),
        (
            AdmitError::TeamDeleted,
            AdmissionFailure::Blocked(team.clone()),
        ),
        (
            AdmitError::Fenced,
            AdmissionFailure::InvalidPlan("the operation was archived".to_owned()),
        ),
        (
            AdmitError::RootMissing,
            AdmissionFailure::InvalidPlan("the request has no root operation".to_owned()),
        ),
        (
            AdmitError::InvalidBatch("duplicate operation key"),
            AdmissionFailure::InvalidPlan(
                "invalid admission batch: duplicate operation key".to_owned(),
            ),
        ),
        (
            AdmitError::Billing(BillingError::StaleGeneration {
                presented: 1,
                current: 2,
            }),
            AdmissionFailure::LeaseLost,
        ),
        (
            AdmitError::Effect(EffectError::ParentNotFound),
            AdmissionFailure::PreviousResponseNotFound,
        ),
        (
            AdmitError::Effect(EffectError::ParentNotCompleted),
            AdmissionFailure::PreviousResponseNotCompleted,
        ),
    ];
    for (error, want) in cases {
        assert_eq!(
            AdmissionFailure::from_admit(error.clone(), &team),
            want,
            "{error:?}"
        );
    }
}

/// End-user failures map without a catch-all (E-T20-1): an organization that no longer exists
/// is `Forbidden`, auto-creation disabled is 403, the cap is `EndUserCapacityExceeded`.
#[test]
fn end_user_errors_map_explicitly() {
    let cases = [
        (
            EndUserError::NotFound,
            AdmissionFailure::Forbidden,
            Some(DomainError::Forbidden),
        ),
        (
            EndUserError::AutoCreateDisabled,
            AdmissionFailure::EndUserAutoCreateDisabled,
            Some(DomainError::Forbidden),
        ),
        (
            EndUserError::CapacityExceeded,
            AdmissionFailure::EndUserCapacityExceeded,
            Some(DomainError::EndUserCapacityExceeded),
        ),
        (
            EndUserError::Persistence("down".to_owned()),
            AdmissionFailure::PersistenceUnavailable,
            None,
        ),
    ];
    for (error, want, domain) in cases {
        let failure = AdmissionFailure::from(error.clone());
        assert_eq!(failure, want, "{error:?}");
        assert_eq!(failure.to_domain(), domain, "{error:?}");
    }
}

/// The P3 categories of the failures without a dedicated e2e case: 503-class failures carry no
/// domain error, the PTU share is a 400 `request_exceeds_ptu_share`, an unboundable cost is the
/// domain `Unboundable`.
#[test]
fn failure_categories_for_p3() {
    for failure in [
        AdmissionFailure::PersistenceUnavailable,
        AdmissionFailure::ConcurrencyUnavailable,
        AdmissionFailure::RateLimiterUnavailable,
        AdmissionFailure::BacklogBlocked(BacklogBlocked::Org),
        AdmissionFailure::NotReady,
        AdmissionFailure::LeaseLost,
    ] {
        assert!(failure.unavailable(), "{failure:?}");
        assert_eq!(failure.to_domain(), None, "{failure:?}");
    }
    let ptu = AdmissionFailure::PtuShareExceeded(PtuShareExceeded {
        estimate: 300,
        allowed: 250,
    });
    assert!(!ptu.unavailable());
    match ptu.to_domain() {
        Some(DomainError::InvalidRequest { reason }) => {
            assert!(reason.starts_with("request_exceeds_ptu_share"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    let unboundable = AdmissionFailure::Unboundable(Unboundable {
        unit: "output_text",
        reason: "missing_input",
    });
    assert_eq!(unboundable.to_domain(), Some(DomainError::Unboundable));
    assert_eq!(
        AdmissionFailure::ModelNotAllowed.to_domain(),
        Some(DomainError::ModelNotAllowed)
    );
}

/// `code()` is the single source of P3's error codes (E-T21-1 ②): every variant has its own,
/// a zero limit is `limit_is_zero` and a contract pause is told apart from a backlog block.
#[test]
fn every_failure_has_its_p3_code() {
    let scope = LimitScope::owner(ScopeKind::Key, Ulid::new().to_string());
    let rate_limited = |limit_is_zero| {
        AdmissionFailure::RateLimited(Box::new(RateLimitRejection {
            scope: scope.clone(),
            kind: LimitKind::Requests,
            retry_after: None,
            reset_at: None,
            limit_is_zero,
            headers: RateLimitHeaders::default(),
            message: "rate limited".to_owned(),
        }))
    };
    let cases = [
        (rate_limited(true), "limit_is_zero"),
        (rate_limited(false), "rate_limited"),
        (
            AdmissionFailure::BudgetExceeded {
                scope: scope.clone(),
            },
            "budget_exceeded",
        ),
        (AdmissionFailure::ModelNotAllowed, "model_not_allowed"),
        (AdmissionFailure::Blocked(scope.clone()), "blocked"),
        (AdmissionFailure::Expired(scope.clone()), "expired"),
        (
            AdmissionFailure::TagNotAllowed {
                tag: "t".to_owned(),
            },
            "tag_not_allowed",
        ),
        (AdmissionFailure::Forbidden, "forbidden"),
        (
            AdmissionFailure::EndUserCapacityExceeded,
            "end_user_capacity_exceeded",
        ),
        (
            AdmissionFailure::EndUserAutoCreateDisabled,
            "end_user_auto_create_disabled",
        ),
        (
            AdmissionFailure::PtuShareExceeded(PtuShareExceeded {
                estimate: 300,
                allowed: 250,
            }),
            "request_exceeds_ptu_share",
        ),
        (
            AdmissionFailure::BacklogBlocked(BacklogBlocked::ContractPaused),
            "deployment_contract_paused",
        ),
        (
            AdmissionFailure::BacklogBlocked(BacklogBlocked::Org),
            "billing_backlog_exceeded",
        ),
        (
            AdmissionFailure::BacklogBlocked(BacklogBlocked::Platform),
            "billing_backlog_exceeded",
        ),
        (
            AdmissionFailure::ConcurrencyUnavailable,
            "concurrency_unavailable",
        ),
        (
            AdmissionFailure::RateLimiterUnavailable,
            "ratelimit_unavailable",
        ),
        (
            AdmissionFailure::PersistenceUnavailable,
            "persistence_unavailable",
        ),
        (AdmissionFailure::NotReady, "not_ready"),
        (AdmissionFailure::LeaseLost, "lease_lost"),
        (
            AdmissionFailure::Unboundable(Unboundable {
                unit: "output_text",
                reason: "missing_input",
            }),
            "cost_unbounded",
        ),
        (
            AdmissionFailure::InvalidPlan("x".to_owned()),
            "invalid_plan",
        ),
    ];
    for (failure, code) in cases {
        assert_eq!(failure.code(), code, "{failure:?}");
    }
}

/// One model-group scope of the degraded limiter (D34): a `low` class of half the group's
/// capacity, enforced from the first request (threshold 0), and an rpm limit that applies only
/// under upstream pressure.
fn degraded_group_request(group: &LimitScope, precheck_only: bool) -> AdmitRequest {
    AdmitRequest {
        request_token: Ulid::new().to_string(),
        scopes: vec![ScopeRequest {
            scope: group.clone(),
            limits: RateLimits {
                rpm: Some(1),
                enforce: Enforce::OnUpstreamPressure,
                ..RateLimits::default()
            },
            rpm_cost: 1,
            tpm_cost: 10,
            take_permit: false,
            priority: Some(PriorityCheck {
                class: "low".to_owned(),
                share: Decimal::new(5, 1),
                saturation_threshold: Decimal::ZERO,
                capacity_rpm: Some(2),
                capacity_tpm: Some(1_000),
            }),
        }],
        precheck_only,
        upstream_pressure: false,
    }
}

/// The degraded per-instance limiter (D34) judges the priority share of a saturated group like
/// Redis does: a precheck writes nothing, an `OnUpstreamPressure` limit is not enforced without
/// pressure, the class takes `floor(capacity × share)` requests, and compensating a grant gives
/// its class counts back.
#[test]
fn degraded_limiter_enforces_and_compensates_priority_classes() {
    let (_live_tx, live) = watch::channel(1_u32);
    let local = LocalLimiter::new(live);
    let group = LimitScope::owner(ScopeKind::ModelGroup, Ulid::new().to_string());
    // A precheck admits and writes nothing: the class still has its one request left after it.
    assert!(matches!(
        local.admit(&degraded_group_request(&group, true)),
        AdmitOutcome::Admitted(_)
    ));
    let grants = match local.admit(&degraded_group_request(&group, false)) {
        AdmitOutcome::Admitted(grants) => grants,
        other => panic!("{other:?}"),
    };
    let class = grants[0].priority.clone().unwrap();
    assert_eq!(class.class, "low");
    assert_eq!(class.rpm_window, grants[0].rpm_window);
    assert_eq!(class.tpm_window, grants[0].window_index);
    // The class share of 2 rpm at 0.5 is 1 request; the scope's own rpm of 1 is not enforced
    // (no upstream pressure), so the second request is refused by the class share alone.
    match local.admit(&degraded_group_request(&group, false)) {
        AdmitOutcome::Rejected {
            scope,
            kind,
            limit_is_zero,
            compensated,
            ..
        } => {
            assert_eq!(scope, group);
            assert_eq!(kind, LimitKind::PriorityShare);
            assert!(!limit_is_zero);
            assert!(compensated);
        }
        other => panic!("{other:?}"),
    }
    // Rolling the grant back frees the class request again.
    local.compensate(&grants);
    assert!(matches!(
        local.admit(&degraded_group_request(&group, false)),
        AdmitOutcome::Admitted(_)
    ));
    // Below its saturation threshold a group enforces no share, and a dimension without a
    // known capacity is never checked: the class counts but every request is admitted.
    let calm = LimitScope::owner(ScopeKind::ModelGroup, Ulid::new().to_string());
    for _ in 0..3 {
        let mut request = degraded_group_request(&calm, false);
        if let Some(priority) = request.scopes[0].priority.as_mut() {
            priority.saturation_threshold = Decimal::ONE;
            priority.capacity_rpm = None;
        }
        match local.admit(&request) {
            AdmitOutcome::Admitted(grants) => {
                assert_eq!(grants[0].priority.as_ref().unwrap().class, "low");
            }
            other => panic!("{other:?}"),
        }
    }
}

/// D9 under failures: an alert write that fails (its connection cut while it waited on the
/// outbox) is logged and forgotten, so a later refresh writes it; a refresh while PostgreSQL is
/// unreachable is logged and keeps the last snapshot; at shutdown the alert writes still in
/// flight are completed.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn backlog_failures_are_logged_and_alerts_retried() {
    bounded(async {
        let l = Ledger::open("app_admission_backlog_failures", 2).await;
        let d = l.deployment().await;
        let org = OrgId::new(l.tenant.org);
        uncertain(&l, l.tenant, d, 2).await;
        let (logs, _guard) = capture_logs();
        let mut holder = l.pool.begin().await.unwrap();
        sqlx::query!("LOCK TABLE event_outbox IN ACCESS EXCLUSIVE MODE")
            .execute(&mut *holder)
            .await
            .unwrap();
        // The guard's ledger gives up acquiring after one second, so a refresh while
        // PostgreSQL is closed fails within the case.
        let quick = l.quick_pools().await;
        let repo = PgBillingRepo::new(
            &quick,
            BillingConfig {
                lease_ttl: Duration::from_secs(600),
                accrual_lookback_days: 7,
            },
            Arc::new(UlidGen),
        );
        let stop = CancellationToken::new();
        let (guard, refresh) = BacklogGuard::new(repo, config(1, 1000), stop.clone());
        let refresh = tokio::spawn(refresh);
        eventually(&guard, org, Some(d), false, Err(BacklogBlocked::Org)).await;
        wait_for_lock_waiters(&l.pool, 1).await;
        terminate_own_backends(&l.db, LEDGER_APP).await.unwrap();
        logged_times(&logs, "uncertain_backlog_alert_failed", 1).await;
        holder.rollback().await.unwrap();
        let start = Instant::now();
        while backlog_alerts(&l.pool).await.len() != 1 {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "the alert was not retried"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let (closed, _) = l.db.close_to_new_connections().await.unwrap();
        logged_times(&logs, "billing_backlog_refresh_failed", 1).await;
        assert_eq!(guard.check(org, Some(d), false), Err(BacklogBlocked::Org));
        closed.reopen().await.unwrap();
        stop.cancel();
        refresh.await.unwrap();

        // One refresh (the first tick), then shutdown before the next one: the alert written
        // by it is joined by the shutdown drain.
        let other = TenantFixture::insert_org_team_key(&l.pool).await.unwrap();
        uncertain(&l, other, d, 2).await;
        let stop = CancellationToken::new();
        let slow = BacklogConfig {
            refresh: Duration::from_secs(60),
            ..config(1, 1000)
        };
        let (guard, refresh) = BacklogGuard::new(l.repo.clone(), slow, stop.clone());
        let refresh = tokio::spawn(refresh);
        eventually(
            &guard,
            OrgId::new(other.org),
            Some(d),
            false,
            Err(BacklogBlocked::Org),
        )
        .await;
        let start = Instant::now();
        while backlog_alerts(&l.pool).await.len() != 2 {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "no alert for the second org"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        stop.cancel();
        refresh.await.unwrap();
        quick.close().await.unwrap();
        l.close().await;
    })
    .await;
}

/// E-FR-1 ⑥: uncertain operations without a deployment count in their organization's
/// organization-level backlog; over the threshold that organization's operations without a
/// deployment are refused (and alerted once), its deployment admissions are not.
#[tokio::test]
async fn org_level_backlog_blocks_only_operations_without_deployment() {
    bounded(async {
        let l = Ledger::open("app_admission_backlog_unplaced", 2).await;
        let d = l.deployment().await;
        let mut batch = l.batch(Vec::new(), "0.01");
        let template = batch.ops[0].clone();
        batch.ops = (0..3)
            .map(|part| {
                let mut op = template.clone();
                op.key.part_index = part;
                op
            })
            .collect();
        let ids: Vec<OperationId> = l
            .repo
            .admit(batch)
            .await
            .unwrap()
            .ops
            .iter()
            .map(|op| op.id)
            .collect();
        let lease = l
            .repo
            .dispatch(&ids, InstanceId::new(Ulid::new()))
            .await
            .unwrap()
            .lease;
        let items = ids
            .iter()
            .map(|op| settlement(&l, *op, Money::ZERO, SettlementBasis::Unknown))
            .collect();
        l.repo
            .settle(SettlementBatch {
                effects: Vec::new(),
                lease: Some(lease),
                items,
                release: Vec::new(),
            })
            .await
            .unwrap();
        let stop = CancellationToken::new();
        let (guard, refresh) = BacklogGuard::new(l.repo.clone(), config(2, 1000), stop.clone());
        tokio::spawn(refresh);
        let a = OrgId::new(l.tenant.org);
        eventually(&guard, a, None, false, Err(BacklogBlocked::OrgUnplaced)).await;
        assert_eq!(guard.check(a, Some(d), true), Ok(()));
        assert_eq!(guard.check(OrgId::new(Ulid::new()), None, false), Ok(()));
        tokio::time::sleep(Duration::from_millis(350)).await;
        let alerts = backlog_alerts(&l.pool).await;
        assert_eq!(alerts.len(), 1, "{alerts:?}");
        assert_eq!(alerts[0].0, Some(to_uuid(a.ulid())));
        let dedup = alerts[0].1.clone().unwrap();
        // `uncertain_backlog:org:<org>:<UTC hour>`: the organization alone is the subject.
        let hour = dedup
            .strip_prefix(&format!("uncertain_backlog:org:{a}:"))
            .unwrap_or_else(|| panic!("{dedup}"));
        assert_eq!(hour.len(), "YYYY-MM-DDTHH".len(), "{dedup}");
        stop.cancel();
        l.close().await;
    })
    .await;
}

/// `(dedup_key)` of every license alert of `alert_type`, oldest first.
async fn license_alerts(pool: &PgPool, alert_type: &str) -> Vec<Option<String>> {
    sqlx::query_scalar!(
        "SELECT dedup_key FROM event_outbox
         WHERE kind = 'license' AND metadata->>'alert_type' = $1 ORDER BY created_seq",
        alert_type
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

fn shared_group_setup(licensed: bool) -> e2e::Setup {
    e2e::Setup {
        deployments: vec![(Some(600), Some(1)), (Some(400), Some(2))],
        ptu_share: Some(Decimal::new(25, 2)),
        licensed,
        ..e2e::Setup::default()
    }
}

/// A.3.3.1 D-P4 (plan Task 30): without `priority_reservation` the group runs on the fair share,
/// so the default class is not held to its priority share, the skip is counted and alerted once
/// per hour and group; with it the share is enforced as before (`e2e::
/// ptu_and_priority_shares_are_enforced_by_admission` has the same data).
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn d_p4_unlicensed_priority_reservation_falls_back_to_fair_share() {
    bounded(async {
        let feature = FeatureId::PriorityReservation;
        let s = e2e::Stack::open("adm_d_p4_unlicensed", shared_group_setup(false)).await;
        let p = s.principal().await;
        let mut held = Vec::new();
        for _ in 0..4 {
            held.push(
                s.service
                    .admit(&p, AdmissionShape::CALL, s.plan_tokens(None, 150, 50))
                    .await
                    .unwrap(),
            );
        }
        assert_eq!(s.licensing.counters().skipped_total(feature), 4);
        let start = Instant::now();
        let alerts = loop {
            let alerts = license_alerts(&s.fx.h.pool, "license_feature_skipped").await;
            if !alerts.is_empty() || start.elapsed() > Duration::from_secs(10) {
                break alerts;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        let alerts_after = license_alerts(&s.fx.h.pool, "license_feature_skipped").await;
        assert_eq!(
            alerts, alerts_after,
            "one alert per feature and group and hour"
        );
        assert_eq!(alerts.len(), 1, "{alerts:?}");
        assert!(
            alerts[0].as_deref().unwrap().starts_with(&format!(
                "license_feature_skipped:priority_reservation:model_group:{}:",
                s.group
            )),
            "{alerts:?}"
        );
        for t in held {
            s.service.abandon(t).await;
        }
        s.close().await;

        let s = e2e::Stack::open("adm_d_p4_licensed", shared_group_setup(true)).await;
        let p = s.principal().await;
        let mut held = Vec::new();
        for _ in 0..3 {
            held.push(
                s.service
                    .admit(&p, AdmissionShape::CALL, s.plan_tokens(None, 150, 50))
                    .await
                    .unwrap(),
            );
        }
        let failure = s
            .service
            .admit(&p, AdmissionShape::CALL, s.plan_tokens(None, 150, 50))
            .await
            .unwrap_err();
        assert!(
            matches!(
                &failure,
                AdmissionFailure::RateLimited(r) if r.kind == LimitKind::PriorityShare
            ),
            "{failure:?}"
        );
        assert_eq!(s.licensing.counters().skipped_total(feature), 0);
        assert!(
            license_alerts(&s.fx.h.pool, "license_feature_skipped")
                .await
                .is_empty()
        );
        for t in held {
            s.service.abandon(t).await;
        }
        s.close().await;
    })
    .await;
}
