//! Admission (plan Task 11, Task 21): the backlog guard over the real ledger (§8.7 backlog
//! isolation, §8.2 contract pause; D9, R8) — the uncertain counts come from real
//! `Settle { Unknown }` transitions and the pause from a real contract overage — and the explicit
//! failure mappings of the admission service (E-T10-1, E-T20-1). The orchestration itself is
//! covered end to end in [`e2e`]; the live Redis failover in [`live`].

pub(crate) mod e2e;
mod live;
mod refusals;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use jiff::Timestamp;
use litellm_app::UlidGen;
use litellm_app::admission::backlog::{BacklogBlocked, BacklogConfig, BacklogGuard};
use litellm_app::admission::degrade::LocalLimiter;
use litellm_app::admission::{
    AdmissionFailure, AdmissionShape, RateLimitRejection, SettleError, ToolCallPlan,
};
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::admission::priority::PtuShareExceeded;
use litellm_domain::authz::{Caller, KeyScope};
use litellm_domain::billing::{BillingEvent, SettlementBasis};
use litellm_domain::cost::bound::{Unboundable, UpperBound};
use litellm_domain::cost::meter::{Meter, OutputUnit, TokenKind};
use litellm_domain::error::DomainError;
use litellm_domain::ids::{DeploymentId, InstanceId, McpServerId, OperationId, OrgId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::limits::{Enforce, LimitScope, RateLimits, ScopeKind};
use litellm_domain::money::{Money, Quantity};
use litellm_domain::ratelimit::RetryAfter;
use litellm_domain::resource::ResourceRef;
use litellm_domain::usage::Usage;
use litellm_infra_postgres::billing::{BillingConfig, PgBillingRepo};
use litellm_infra_postgres::ids::to_uuid;
use litellm_ports::billing::{
    AdmitError, BillingError, BillingRepo, EffectError, SettleItem, Settled, SettlementBatch,
};
use litellm_ports::end_users::EndUserError;
use litellm_ports::jobs::JobError;
use litellm_ports::limits::{AdmitOutcome, AdmitRequest, LimitKind, PriorityCheck, ScopeRequest};
use litellm_test_suite::pg::terminate_own_backends;
use litellm_test_suite::spans::SpanCapture;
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
        AdmissionFailure::Maintenance,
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
        (AdmissionFailure::Maintenance, "maintenance"),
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

fn rejection_of(kind: LimitKind, retry_after: Option<RetryAfter>) -> RateLimitRejection {
    RateLimitRejection {
        scope: LimitScope::owner(ScopeKind::Key, "key-1".to_owned()),
        kind,
        retry_after,
        reset_at: None,
        limit_is_zero: false,
        headers: RateLimitHeaders::default(),
        message: "rate limited".to_owned(),
    }
}

/// `rate_limit_type` names the dimension that rejected: daily tokens read as tokens, and the two
/// scopes that are not windows (priority share, iteration cap) have their own names.
#[test]
fn rate_limit_rejections_name_the_limit_that_rejected() {
    for (kind, name) in [
        (LimitKind::Requests, "requests"),
        (LimitKind::Tokens, "tokens"),
        (LimitKind::Concurrency, "concurrency"),
        (LimitKind::DailyTokens, "tokens"),
        (LimitKind::PriorityShare, "priority_share"),
        (LimitKind::IterationCap, "iteration_cap"),
    ] {
        assert_eq!(rejection_of(kind, None).limit_type(), name, "{kind:?}");
    }
}

/// Every failure a client can see maps to one domain error: a rate limit carries its retry time
/// (0 when the limit never frees), blocked and expired entities are 403, and the refusals about a
/// parent response or a batch input are invalid requests with their own message.
#[test]
fn failures_the_client_sees_map_to_their_domain_errors() {
    let scope = LimitScope::owner(ScopeKind::Team, "team-1".to_owned());
    let limited = |retry_after| {
        AdmissionFailure::RateLimited(Box::new(rejection_of(LimitKind::Requests, retry_after)))
    };
    let key = LimitScope::owner(ScopeKind::Key, "key-1".to_owned());
    assert_eq!(
        limited(Some(RetryAfter { secs: 7 })).to_domain(),
        Some(DomainError::RateLimited {
            scope: key.clone(),
            retry_after: RetryAfter { secs: 7 }
        })
    );
    assert_eq!(
        limited(None).to_domain(),
        Some(DomainError::RateLimited {
            scope: key,
            retry_after: RetryAfter { secs: 0 }
        }),
        "a limit that never frees has no retry time"
    );
    assert_eq!(
        AdmissionFailure::BudgetExceeded {
            scope: scope.clone()
        }
        .to_domain(),
        Some(DomainError::BudgetExceeded {
            scope: scope.clone()
        })
    );
    for forbidden in [
        AdmissionFailure::Blocked(scope.clone()),
        AdmissionFailure::Expired(scope.clone()),
        AdmissionFailure::Forbidden,
    ] {
        assert_eq!(
            forbidden.to_domain(),
            Some(DomainError::Forbidden),
            "{forbidden:?}"
        );
    }
    let invalid = |failure: AdmissionFailure, reason: &str| {
        assert_eq!(
            failure.to_domain(),
            Some(DomainError::InvalidRequest {
                reason: reason.to_owned()
            })
        );
    };
    invalid(
        AdmissionFailure::TagNotAllowed {
            tag: "gpu".to_owned(),
        },
        "tag_not_allowed: gpu",
    );
    invalid(
        AdmissionFailure::PreviousResponseNotFound,
        "previous response not found",
    );
    invalid(
        AdmissionFailure::BatchInputChanged,
        "the batch input changed",
    );
    assert_eq!(
        AdmissionFailure::PreviousResponseNotCompleted.to_domain(),
        Some(DomainError::PreviousResponseNotCompleted)
    );
    assert_eq!(
        AdmissionFailure::InvalidPlan("x".to_owned()).to_domain(),
        None,
        "a caller defect has no client-facing error"
    );
}

/// The codes of the refusals about a parent response, a batch input and an agent session budget,
/// which the table of every code does not reach.
#[test]
fn response_batch_and_session_refusals_have_their_codes() {
    let session = LimitScope::owner(ScopeKind::AgentSession, "org:session".to_owned());
    for (failure, code, unavailable) in [
        (
            AdmissionFailure::PreviousResponseNotFound,
            "previous_response_not_found",
            false,
        ),
        (
            AdmissionFailure::PreviousResponseNotCompleted,
            "previous_response_not_completed",
            false,
        ),
        (
            AdmissionFailure::BatchInputChanged,
            "batch_input_changed",
            false,
        ),
        (
            AdmissionFailure::BudgetExceeded { scope: session },
            "session_budget_exceeded",
            false,
        ),
    ] {
        assert_eq!(failure.code(), code, "{failure:?}");
        assert_eq!(failure.unavailable(), unavailable, "{failure:?}");
    }
    let team = LimitScope::owner(ScopeKind::Team, "team-1".to_owned());
    assert_eq!(
        AdmissionFailure::from_admit(AdmitError::Effect(EffectError::BatchInputChanged), &team),
        AdmissionFailure::BatchInputChanged
    );
}

/// A batch over its cap of queued tokens is a 429 on the owner's own enqueued-tokens scope, with
/// no retry time (only a batch that ends frees room); a cap of 0 is `limit_is_zero`.
#[test]
fn a_batch_over_its_queued_token_cap_is_refused_without_a_retry_time() {
    let owner = LimitScope::owner(ScopeKind::Team, "team-1".to_owned());
    for (cap, zero, code) in [
        (0_u64, true, "limit_is_zero"),
        (5_000, false, "rate_limited"),
    ] {
        let failure = AdmissionFailure::from_admit(
            AdmitError::Effect(EffectError::EnqueuedExceeded {
                scope: owner.clone(),
                cap,
            }),
            &owner,
        );
        let AdmissionFailure::RateLimited(rejection) = &failure else {
            panic!("{failure:?}")
        };
        assert_eq!(rejection.kind, LimitKind::Tokens);
        assert_eq!(
            rejection.scope,
            LimitScope::owner(
                ScopeKind::EnqueuedTokens,
                format!("{}:{}", owner.kind, owner.id)
            )
        );
        assert_eq!((rejection.retry_after, rejection.reset_at), (None, None));
        assert_eq!(rejection.limit_is_zero, zero);
        assert!(
            rejection.message.contains(&format!("Limit: {cap}")),
            "{}",
            rejection.message
        );
        assert!(rejection.message.contains(&rejection.scope.to_string()));
        assert_eq!(rejection.limit_type(), "tokens");
        assert_eq!(failure.code(), code);
        assert!(!failure.unavailable());
    }
}

/// Each failure reads as the message its log line and error body carry.
#[test]
fn failures_read_as_their_messages() {
    let scope = LimitScope::owner(ScopeKind::Team, "team-1".to_owned());
    let table = [
        (
            AdmissionFailure::ModelNotAllowed,
            "model not allowed".to_owned(),
        ),
        (AdmissionFailure::Forbidden, "forbidden".to_owned()),
        (
            AdmissionFailure::EndUserCapacityExceeded,
            "end_user_capacity_exceeded".to_owned(),
        ),
        (
            AdmissionFailure::EndUserAutoCreateDisabled,
            "end-user auto-creation is disabled".to_owned(),
        ),
        (
            AdmissionFailure::ConcurrencyUnavailable,
            "concurrency_unavailable".to_owned(),
        ),
        (
            AdmissionFailure::RateLimiterUnavailable,
            "rate limiter unavailable".to_owned(),
        ),
        (
            AdmissionFailure::PersistenceUnavailable,
            "persistence unavailable".to_owned(),
        ),
        (
            AdmissionFailure::NotReady,
            "configuration not ready".to_owned(),
        ),
        (AdmissionFailure::Maintenance, "maintenance".to_owned()),
        (
            AdmissionFailure::LeaseLost,
            "the billing lease was lost".to_owned(),
        ),
        (
            AdmissionFailure::PreviousResponseNotFound,
            "previous response not found".to_owned(),
        ),
        (
            AdmissionFailure::PreviousResponseNotCompleted,
            "previous response is not completed".to_owned(),
        ),
        (
            AdmissionFailure::BatchInputChanged,
            "the batch input changed".to_owned(),
        ),
        (
            AdmissionFailure::InvalidPlan("x".to_owned()),
            "invalid call plan: x".to_owned(),
        ),
        (
            AdmissionFailure::TagNotAllowed {
                tag: "gpu".to_owned(),
            },
            "tag_not_allowed: gpu".to_owned(),
        ),
        (
            AdmissionFailure::BudgetExceeded {
                scope: scope.clone(),
            },
            format!("budget exceeded for {scope}"),
        ),
        (
            AdmissionFailure::Blocked(scope.clone()),
            format!("{scope} is blocked"),
        ),
        (
            AdmissionFailure::Expired(scope.clone()),
            format!("{scope} has expired"),
        ),
        (
            AdmissionFailure::RateLimited(Box::new(rejection_of(LimitKind::Requests, None))),
            "rate limited".to_owned(),
        ),
    ];
    for (failure, message) in table {
        assert_eq!(failure.to_string(), message, "{failure:?}");
    }
    let uncertain = SettleError::Uncertain {
        settled: Settled { items: Vec::new() },
        uncertain: vec![OperationId::new(Ulid::new()), OperationId::new(Ulid::new())],
    };
    assert_eq!(
        uncertain.to_string(),
        "2 operations left uncertain after the lease was lost"
    );
    assert_eq!(
        SettleError::Failed(BillingError::LeaseLost).to_string(),
        BillingError::LeaseLost.to_string()
    );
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

fn tool_limits_setup(rpm: Option<i32>, max_concurrent: Option<i32>) -> e2e::Setup {
    e2e::Setup {
        team_policy: Some(e2e::policy(
            None,
            Some(e2e::rates(Some(100), Some(1_000), Some(5))),
        )),
        mcp: e2e::McpSetup {
            rpm,
            max_concurrent,
        },
        ..e2e::Setup::default()
    }
}

fn rate_limited(failure: AdmissionFailure) -> RateLimitRejection {
    match failure {
        AdmissionFailure::RateLimited(rejection) => *rejection,
        other => panic!("{other:?}"),
    }
}

/// §8.10.8 step 4: a tool call counts a request and takes a permit on the principal's scopes and
/// on the server's own scope, and no token anywhere; the server's cap rejects on the server's
/// scope and the rejection leaves the principal's counters as the held call left them.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn tool_call_checks_principal_and_server_rpm_and_concurrency_without_tpm() {
    bounded(async {
        let s = e2e::Stack::open("adm_tool_limits", tool_limits_setup(Some(2), Some(1))).await;
        let p = s.principal().await;
        let held = s
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL, s.tool_plan(None))
            .await
            .unwrap();
        assert!(held.operations().is_empty());
        assert_eq!(s.counters(&s.team_scope()).await, (1, 0, 1));
        assert_eq!(s.counters(&s.server_scope()).await, (1, 0, 1));

        let blocked = rate_limited(
            s.service
                .admit_tool(&p, AdmissionShape::TOOL_CALL, s.tool_plan(None))
                .await
                .unwrap_err(),
        );
        assert_eq!(blocked.scope, s.server_scope());
        assert_eq!(blocked.kind, LimitKind::Concurrency);
        assert_eq!(s.counters(&s.team_scope()).await, (1, 0, 1));

        s.service.settle(held, Vec::new(), 0).await.unwrap();
        s.counters_become(&s.server_scope(), (1, 0, 0)).await;
        s.counters_become(&s.team_scope(), (1, 0, 0)).await;
        let second = s
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL, s.tool_plan(None))
            .await
            .unwrap();
        s.service.settle(second, Vec::new(), 0).await.unwrap();
        s.counters_become(&s.server_scope(), (2, 0, 0)).await;

        let over_rpm = rate_limited(
            s.service
                .admit_tool(&p, AdmissionShape::TOOL_CALL, s.tool_plan(None))
                .await
                .unwrap_err(),
        );
        assert_eq!(over_rpm.scope, s.server_scope());
        assert_eq!(over_rpm.kind, LimitKind::Requests);
        s.close().await;
    })
    .await;
}

/// The server's cap does not depend on how many gateway instances there are: two services over
/// one Redis share its permits, the third concurrent call is refused by whichever asks, and a
/// permit given back is taken by the other instance.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn server_concurrency_cap_is_global_across_two_admission_instances() {
    bounded(async {
        let s = e2e::Stack::open("adm_tool_global_cap", tool_limits_setup(None, Some(2))).await;
        let p = s.principal().await;
        let other = s.service_with(s.cfg);
        let a = s
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL, s.tool_plan(None))
            .await
            .unwrap();
        let b = other
            .admit_tool(&p, AdmissionShape::TOOL_CALL, s.tool_plan(None))
            .await
            .unwrap();
        assert_eq!(s.permits(&s.server_scope()).await.len(), 2);
        for service in [&s.service, &other] {
            let refused = rate_limited(
                service
                    .admit_tool(&p, AdmissionShape::TOOL_CALL, s.tool_plan(None))
                    .await
                    .unwrap_err(),
            );
            assert_eq!(refused.scope, s.server_scope());
            assert_eq!(refused.kind, LimitKind::Concurrency);
        }
        other.settle(b, Vec::new(), 0).await.unwrap();
        s.counters_become(&s.server_scope(), (2, 0, 1)).await;
        let again = s
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL, s.tool_plan(None))
            .await
            .unwrap();
        s.service.settle(a, Vec::new(), 0).await.unwrap();
        s.service.settle(again, Vec::new(), 0).await.unwrap();
        s.close().await;
    })
    .await;
}

/// §8.2: with Redis gone a permit is always refused, and a rate limit without a permit follows
/// `fail_open`: refused when closed, judged on this instance's counters when open.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn tool_call_fails_closed_when_redis_is_down() {
    bounded(async {
        let permit = e2e::Stack::open(
            "adm_tool_redis_down_permit",
            e2e::Setup {
                redis: e2e::RedisChoice::Unreachable,
                fail_open: true,
                ..tool_limits_setup(None, Some(1))
            },
        )
        .await;
        let p = permit.principal().await;
        let refused = permit
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL, permit.tool_plan(None))
            .await
            .unwrap_err();
        assert_eq!(refused, AdmissionFailure::ConcurrencyUnavailable);
        permit.close().await;

        let rate_only = e2e::Stack::open(
            "adm_tool_redis_down_rate",
            e2e::Setup {
                redis: e2e::RedisChoice::Unreachable,
                team_policy: None,
                ..tool_limits_setup(Some(5), None)
            },
        )
        .await;
        let p = rate_only.principal().await;
        let refused = rate_only
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL, rate_only.tool_plan(None))
            .await
            .unwrap_err();
        assert_eq!(refused, AdmissionFailure::RateLimiterUnavailable);
        let open = rate_only.service_with(litellm_app::admission::AdmissionConfig {
            fail_open: true,
            ..rate_only.cfg
        });
        let admitted = open
            .admit_tool(&p, AdmissionShape::TOOL_CALL, rate_only.tool_plan(None))
            .await
            .unwrap();
        open.settle(admitted, Vec::new(), 0).await.unwrap();
        rate_only.close().await;
    })
    .await;
}

/// §8.10.16: a priced call reserves its bound in one admission transaction, on the team's and the
/// key's budgets.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn priced_call_reserves_in_one_pg_transaction_across_principal_budgets() {
    bounded(async {
        let s = e2e::Stack::open(
            "adm_tool_reserve",
            e2e::Setup {
                team_policy: Some(e2e::policy(Some(monthly("10.00")), None)),
                key_policy: Some(e2e::policy(Some(monthly("5.00")), None)),
                ..e2e::Setup::default()
            },
        )
        .await;
        let cap = SpanCapture::install();
        let p = s.principal().await;
        let plan = s.tool_plan(Some("0.25"));
        let key = plan.ops[0].key;
        let ticket = s
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL_BILLED, plan)
            .await
            .unwrap();
        assert_eq!(cap.closed("billing.admit_txn").len(), 1);
        let op = ticket.operation(&key).unwrap();
        assert_eq!(s.state(op).await, "reserved");
        let reserved: Vec<(String, Option<String>, Decimal)> = sqlx::query!(
            "SELECT scope_kind, resource_kind, reserved FROM budget_accounts
              WHERE reserved > 0 ORDER BY scope_kind, resource_kind NULLS FIRST"
        )
        .fetch_all(&s.fx.h.pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| (r.scope_kind, r.resource_kind, r.reserved))
        .collect();
        let quarter = Decimal::new(25, 2);
        assert_eq!(
            reserved,
            vec![
                ("key".to_owned(), None, quarter),
                ("team".to_owned(), None, quarter),
            ]
        );
        s.service.abandon(ticket).await;
        s.close().await;
    })
    .await;
}

fn server_budget_policy(server: McpServerId, hard: &str) -> litellm_domain::limits::LimitPolicy {
    litellm_domain::limits::LimitPolicy {
        resource_budgets: BTreeMap::from([(ResourceRef::McpServer(server), monthly(hard))]),
        ..litellm_domain::limits::LimitPolicy::default()
    }
}

async fn reserved_by_resource(s: &e2e::Stack) -> Vec<(String, Option<String>, Decimal)> {
    sqlx::query!(
        "SELECT scope_kind, resource_kind, reserved FROM budget_accounts
          WHERE reserved > 0 ORDER BY scope_kind, resource_kind NULLS FIRST"
    )
    .fetch_all(&s.fx.h.pool)
    .await
    .unwrap()
    .into_iter()
    .map(|r| (r.scope_kind, r.resource_kind, r.reserved))
    .collect()
}

/// A budget on `(mcp_server, id)` is counted by the tool calls of that server (P2 ledger contract,
/// design §8.10.8): the second call that would pass the hard limit is refused with a 402.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn hard_budget_by_mcp_server_denies_402() {
    bounded(async {
        let mut s = e2e::Stack::open("adm_tool_server_budget", e2e::Setup::default()).await;
        s.set_team(&server_budget_policy(s.server, "0.30"), None)
            .await;
        let p = s.principal().await;
        let first = s
            .service
            .admit_tool(
                &p,
                AdmissionShape::TOOL_CALL_BILLED,
                s.tool_plan(Some("0.25")),
            )
            .await
            .unwrap();
        assert_eq!(
            reserved_by_resource(&s).await,
            vec![(
                "team".to_owned(),
                Some("mcp_server".to_owned()),
                Decimal::new(25, 2)
            )]
        );
        let refused = s
            .service
            .admit_tool(
                &p,
                AdmissionShape::TOOL_CALL_BILLED,
                s.tool_plan(Some("0.25")),
            )
            .await
            .unwrap_err();
        let AdmissionFailure::BudgetExceeded { scope } = &refused else {
            panic!("{refused:?}");
        };
        assert_eq!(scope.resource, Some(ResourceRef::McpServer(s.server)));
        assert_eq!(
            s.operations().await,
            1,
            "the refused call left no operation"
        );
        s.service.abandon(first).await;
        s.close().await;
    })
    .await;
}

/// The budget of one server never counts the calls of another: a reservation on a second server
/// takes nothing from the first server's account and is not held to its limit.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_server_budget_reserves_only_its_own_servers_calls() {
    bounded(async {
        let mut s = e2e::Stack::open("adm_tool_server_budget_cross", e2e::Setup::default()).await;
        let other = McpServerId::new(Ulid::new());
        let other_tool = litellm_domain::ids::McpToolId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO mcp_servers (id, name, transport, url, auth)
             VALUES ($1, 'e2e_tools_other', 'http', 'https://mcp.example.test/other',
                     '{\"kind\":\"none\"}'::jsonb)",
            to_uuid(other.ulid())
        )
        .execute(&s.fx.h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO mcp_tools (id, server_id, tool_name) VALUES ($1, $2, 'echo_other')",
            to_uuid(other_tool.ulid()),
            to_uuid(other.ulid())
        )
        .execute(&s.fx.h.pool)
        .await
        .unwrap();
        s.set_team(&server_budget_policy(s.server, "0.30"), None)
            .await;
        let p = s.principal().await;
        let plan_on_other = || ToolCallPlan {
            server: other,
            tool: other_tool,
            ops: vec![litellm_app::admission::PlannedOp {
                priced_at: jiff::Timestamp::UNIX_EPOCH,
                resource: ResourceRef::McpTool(other_tool),
                ..s.tool_op("0.25")
            }],
            ..s.tool_plan(Some("0.25"))
        };
        let mine = s
            .service
            .admit_tool(
                &p,
                AdmissionShape::TOOL_CALL_BILLED,
                s.tool_plan(Some("0.25")),
            )
            .await
            .unwrap();
        let on_other = [
            s.service
                .admit_tool(&p, AdmissionShape::TOOL_CALL_BILLED, plan_on_other())
                .await
                .unwrap(),
            s.service
                .admit_tool(&p, AdmissionShape::TOOL_CALL_BILLED, plan_on_other())
                .await
                .unwrap(),
        ];
        assert_eq!(
            reserved_by_resource(&s).await,
            vec![(
                "team".to_owned(),
                Some("mcp_server".to_owned()),
                Decimal::new(25, 2)
            )],
            "only the first server's account holds a reservation, and only for its own call"
        );
        s.service.abandon(mine).await;
        for ticket in on_other {
            s.service.abandon(ticket).await;
        }
        s.close().await;
    })
    .await;
}

/// §8.10.8 step 5: a call with no price and no hard budget never reaches PostgreSQL, so it is
/// admitted while the database is down. A priced call is not.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unpriced_call_without_budget_skips_pg() {
    bounded(async {
        let s = e2e::Stack::open("adm_tool_skip_pg", e2e::Setup::default()).await;
        let cap = SpanCapture::install();
        let p = s.principal().await;
        let ticket = s
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL_BILLED, s.tool_plan(None))
            .await
            .unwrap();
        assert!(ticket.operations().is_empty());
        assert!(cap.closed("billing.admit_txn").is_empty());
        assert_eq!(s.operations().await, 0);
        s.service.settle(ticket, Vec::new(), 0).await.unwrap();

        let (quick, repo) = s.quick_repo().await;
        let degraded = s.service_on(&repo);
        let (closed, _) = s.fx.h.db.close_to_new_connections().await.unwrap();
        let ticket = degraded
            .admit_tool(&p, AdmissionShape::TOOL_CALL_BILLED, s.tool_plan(None))
            .await
            .unwrap();
        degraded.settle(ticket, Vec::new(), 0).await.unwrap();
        let priced = degraded
            .admit_tool(
                &p,
                AdmissionShape::TOOL_CALL_BILLED,
                s.tool_plan(Some("0.25")),
            )
            .await
            .unwrap_err();
        assert_eq!(priced, AdmissionFailure::PersistenceUnavailable);
        closed.reopen().await.unwrap();
        quick.close().await.unwrap();
        s.close().await;
    })
    .await;
}

/// An unpriced call under a hard budget is still admitted in the ledger: its zero-bound operation
/// is what makes the budget judge it.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn unpriced_call_under_a_hard_budget_is_admitted_in_the_ledger() {
    bounded(async {
        let s = e2e::Stack::open(
            "adm_tool_unpriced_budget",
            e2e::Setup {
                team_policy: Some(e2e::policy(Some(monthly("10.00")), None)),
                ..e2e::Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let mut plan = s.tool_plan(None);
        plan.ops = vec![s.tool_op("0")];
        let ticket = s
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL_BILLED, plan)
            .await
            .unwrap();
        assert_eq!(ticket.operations().len(), 1);
        assert_eq!(s.in_state("reserved").await, 1);
        s.service.abandon(ticket).await;
        s.close().await;
    })
    .await;
}

/// A plan that contradicts the contract is refused before anything is granted: a priced call on a
/// shape that creates no operation, a priced call without its operation, and an operation that is
/// not a price contract on the call's tool.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn contradicting_tool_plans_are_invalid() {
    bounded(async {
        let s = e2e::Stack::open("adm_tool_bad_plan", tool_limits_setup(None, Some(1))).await;
        let p = s.principal().await;
        let unbilled = s.tool_plan(Some("0.25"));
        let no_op = ToolCallPlan {
            ops: Vec::new(),
            ..s.tool_plan(Some("0.25"))
        };
        let mut metered = s.tool_plan(Some("0.25"));
        metered.ops[0].contract = litellm_domain::billing::SettlementContract::Metered;
        let mut elsewhere = s.tool_plan(Some("0.25"));
        elsewhere.ops[0].resource =
            ResourceRef::McpTool(litellm_domain::ids::McpToolId::new(Ulid::new()));
        for (shape, plan) in [
            (AdmissionShape::TOOL_CALL, unbilled),
            (AdmissionShape::TOOL_CALL_BILLED, no_op),
            (AdmissionShape::TOOL_CALL_BILLED, metered),
            (AdmissionShape::TOOL_CALL_BILLED, elsewhere),
        ] {
            let failure = s.service.admit_tool(&p, shape, plan).await.unwrap_err();
            assert_eq!(failure.code(), "invalid_plan", "{failure:?}");
        }
        assert_eq!(s.counters(&s.server_scope()).await, (0, 0, 0));
        s.close().await;
    })
    .await;
}

/// §8.10.16: every outcome after dispatch settles the price as `Authoritative`: a success, a
/// tool error, a guardrail abort during the call, and a timeout or a downstream cancel whose
/// usage is unknown. A zero settlement of a dispatched call is refused.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn tool_price_settles_authoritative_for_every_dispatched_outcome() {
    bounded(async {
        let s = e2e::Stack::open("adm_tool_outcomes", e2e::Setup::default()).await;
        let p = s.principal().await;
        let authoritative = BillingEvent::Settle {
            basis: SettlementBasis::Authoritative,
        };
        let unknown = BillingEvent::Settle {
            basis: SettlementBasis::Unknown,
        };
        for (outcome, event) in [
            ("success", authoritative),
            ("tool_error", authoritative),
            ("during_abort", authoritative),
            ("timeout", unknown),
            ("downstream_cancel", unknown),
        ] {
            let plan = s.tool_plan(Some("0.25"));
            let key = plan.ops[0].key;
            let mut ticket = s
                .service
                .admit_tool(&p, AdmissionShape::TOOL_CALL_BILLED, plan)
                .await
                .unwrap();
            s.service.dispatch(&mut ticket, &[key]).await.unwrap();
            let op = ticket.operation(&key).unwrap();
            s.service
                .settle(ticket, vec![s.tool_item(op, "0.25", event)], 0)
                .await
                .unwrap();
            assert_eq!(s.state(op).await, "settled", "{outcome}");
            assert_eq!(
                s.basis(op).await.as_deref(),
                Some(SettlementBasis::Authoritative.name()),
                "{outcome}"
            );
        }
        assert_eq!(s.in_state("uncertain").await, 0);

        let plan = s.tool_plan(Some("0.25"));
        let key = plan.ops[0].key;
        let mut ticket = s
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL_BILLED, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut ticket, &[key]).await.unwrap();
        let op = ticket.operation(&key).unwrap();
        let zero = BillingEvent::Settle {
            basis: SettlementBasis::ProvenZero,
        };
        let refused = s
            .service
            .settle(ticket, vec![s.tool_item(op, "0", zero)], 0)
            .await;
        assert!(
            matches!(refused, Err(SettleError::Failed(_))),
            "{refused:?}"
        );
        assert_eq!(s.state(op).await, "dispatched");
        s.close().await;
    })
    .await;
}

/// §8.10.8 step 6: a call refused before dispatch settles `ProvenZero` at zero, its reservation
/// released and its budget untouched.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn pre_dispatch_failure_settles_proven_zero() {
    bounded(async {
        let s = e2e::Stack::open(
            "adm_tool_pre_dispatch",
            e2e::Setup {
                team_policy: Some(e2e::policy(Some(monthly("10.00")), None)),
                ..e2e::Setup::default()
            },
        )
        .await;
        let p = s.principal().await;
        let plan = s.tool_plan(Some("0.25"));
        let key = plan.ops[0].key;
        let ticket = s
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL_BILLED, plan)
            .await
            .unwrap();
        let op = ticket.operation(&key).unwrap();
        s.service
            .settle(
                ticket,
                vec![s.tool_item(op, "0", BillingEvent::CacheHitSettle)],
                0,
            )
            .await
            .unwrap();
        assert_eq!(s.state(op).await, "settled");
        assert_eq!(
            s.basis(op).await.as_deref(),
            Some(SettlementBasis::ProvenZero.name())
        );
        let account =
            sqlx::query!("SELECT settled, reserved FROM budget_accounts WHERE scope_kind = 'team'")
                .fetch_one(&s.fx.h.pool)
                .await
                .unwrap();
        assert_eq!(
            (account.settled, account.reserved),
            (Decimal::ZERO, Decimal::ZERO)
        );
        s.close().await;
    })
    .await;
}

/// §8.10.16: a gateway that dies after dispatch leaves a price-contract operation that recovery
/// settles at its price, `Authoritative`, instead of making it uncertain.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn crash_after_dispatch_settles_price_contract_without_uncertain() {
    bounded(async {
        let s = e2e::Stack::open("adm_tool_crash", e2e::Setup::default()).await;
        let p = s.principal().await;
        let plan = s.tool_plan(Some("0.25"));
        let key = plan.ops[0].key;
        let mut ticket = s
            .service
            .admit_tool(&p, AdmissionShape::TOOL_CALL_BILLED, plan)
            .await
            .unwrap();
        s.service.dispatch(&mut ticket, &[key]).await.unwrap();
        let op = ticket.operation(&key).unwrap();
        s.recover_request(key.request_id).await;
        assert_eq!(s.state(op).await, "settled");
        assert_eq!(
            s.basis(op).await.as_deref(),
            Some(SettlementBasis::Authoritative.name())
        );
        assert_eq!(s.in_state("uncertain").await, 0);
        s.service.abandon(ticket).await;
        s.close().await;
    })
    .await;
}

/// Only an active server of the caller's organization or a global one runs a tool, whatever the
/// caller asks for: an unknown server, another organization's private one and a disabled one are
/// `Forbidden`, and so is a key that holds no `mcp` scope. Nothing is counted for any of them.
#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn tool_call_needs_the_mcp_scope_and_a_server_the_caller_may_run() {
    bounded(async {
        let s = e2e::Stack::open("adm_tool_forbidden", tool_limits_setup(None, Some(1))).await;
        let p = s.principal().await;
        for server in [
            McpServerId::new(Ulid::new()),
            s.foreign_server,
            s.disabled_server,
        ] {
            let plan = ToolCallPlan {
                server,
                ..s.tool_plan(None)
            };
            let failure = s
                .service
                .admit_tool(&p, AdmissionShape::TOOL_CALL, plan)
                .await
                .unwrap_err();
            assert_eq!(failure, AdmissionFailure::Forbidden, "{server}");
        }
        let mut inference_only = (*p).clone();
        if let Caller::Key { scopes, .. } = &mut inference_only.subject.caller {
            scopes.remove(&KeyScope::Mcp);
        }
        let failure = s
            .service
            .admit_tool(
                &inference_only,
                AdmissionShape::TOOL_CALL,
                s.tool_plan(None),
            )
            .await
            .unwrap_err();
        assert_eq!(failure, AdmissionFailure::Forbidden);
        assert_eq!(s.counters(&s.server_scope()).await, (0, 0, 0));
        s.close().await;
    })
    .await;
}
