//! Admission (plan Task 11, Task 21): the backlog guard over the real ledger (§8.7 backlog
//! isolation, §8.2 contract pause; D9, R8) — the uncertain counts come from real
//! `Settle { Unknown }` transitions and the pause from a real contract overage — and the explicit
//! failure mappings of the admission service (E-T10-1, E-T20-1). The orchestration itself is
//! covered end to end in [`e2e`]; the live Redis failover in [`live`].

mod e2e;
mod live;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use jiff::Timestamp;
use litellm_app::admission::AdmissionFailure;
use litellm_app::admission::backlog::{BacklogBlocked, BacklogConfig, BacklogGuard};
use litellm_domain::admission::priority::PtuShareExceeded;
use litellm_domain::billing::{BillingEvent, SettlementBasis};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::meter::{Meter, OutputUnit, TokenKind};
use litellm_domain::error::DomainError;
use litellm_domain::ids::{DeploymentId, InstanceId, OperationId, OrgId, UserId};
use litellm_domain::limits::{LimitScope, ScopeKind};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::usage::Usage;
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::{AdmitError, BillingError, BillingRepo, SettleItem, SettlementBatch};
use litellm_ports::end_users::EndUserError;
use litellm_ports::jobs::JobError;
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use sqlx::PgPool;
use sqlx::types::Uuid;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::infra_postgres::billing::{Ledger, gpt4o_cost, llm_detail, monthly, settlement};
use crate::support::bounded;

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
    deployment: DeploymentId,
    hard_budget: bool,
    want: Result<(), BacklogBlocked>,
) {
    let start = Instant::now();
    while guard.check(org, deployment, hard_budget) != want {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "check({org}, {deployment}, {hard_budget}) is {:?}, want {want:?}",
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
        eventually(&guard, a, d, false, Err(BacklogBlocked::Org)).await;
        assert_eq!(guard.check(b, d, false), Ok(()));
        assert_eq!(guard.check(a, d2, false), Ok(()));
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
        eventually(&guard, c, d, false, Err(BacklogBlocked::Platform)).await;
        assert_eq!(
            guard.check(OrgId::new(l.tenant.org), d, false),
            Err(BacklogBlocked::Platform)
        );
        assert_eq!(guard.check(c, d2, false), Ok(()));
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
        eventually(&guard, a, d, true, Err(BacklogBlocked::ContractPaused)).await;
        assert_eq!(guard.check(a, d, false), Ok(()));
        l.repo
            .clear_contract_pause(d, UserId::new(l.tenant.user))
            .await
            .unwrap();
        eventually(&guard, a, d, true, Ok(())).await;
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
